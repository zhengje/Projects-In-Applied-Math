import FinalKNNMethod as knn_script
import FinalSimilarityMatrixMethod as sim_script
import FinalIMFMethod as imf_script
import FinalGNNMethod as gnn_script
from scipy.sparse import csr_matrix
from statistics import mean
import numpy as np
import pandas as pd
import gc
import torch

# =============================================================================
# 1. LOAD DATASETS
# =============================================================================

dataset = pd.read_csv("Data_Objective.csv")
print(f"Fixed metadata dataset loaded: {len(dataset)} games")

CANDIDATES_PER_MODEL = 100
FINAL_TOP_N = 10
N_RECS = CANDIDATES_PER_MODEL  # Feeds 100 deep candidates per model for high-coverage fusion

input_games = ["Slay the Spire", "Hades", "Into the Breach"]

# -----------------------------------------------------------------------------
# MODEL 1: KNN Content Model
# -----------------------------------------------------------------------------
_, knn_results = knn_script.recommend_games_knn(input_games, dataset, top_n=N_RECS)

# -----------------------------------------------------------------------------
# MODEL 2: Cosine Similarity Matrix
# -----------------------------------------------------------------------------
_, sim_results = sim_script.recommend_games(input_games, dataset, top_n=N_RECS)
del dataset
gc.collect()

# -----------------------------------------------------------------------------
# MODEL 3: Implicit Matrix Factorization Multi
# -----------------------------------------------------------------------------
model, _, _, app_index_map, app_id_to_index_map, game_title, title_to_app_id_map = imf_script.implicit_mf()

valid_app_ids = []
for name in input_games:
    search_name = name.strip().lower()
    app_id = title_to_app_id_map.get(search_name)
    if app_id is not None and app_id in app_id_to_index_map:
        valid_app_ids.append(app_id)

id_indices = [app_id_to_index_map[id] for id in valid_app_ids]
cols = id_indices
rows = [0] * len(cols)
data = [1.0] * len(cols)
user_items = csr_matrix((data, (rows, cols)), shape=(1, model.item_factors.shape[0]))

try:
    ids, scores = model.recommend(
        userid=0,
        user_items=user_items,
        N=N_RECS,
        filter_already_liked_items=True,
        recalculate_user=True
    )
except TypeError:
    ids, scores = model.recommend(
        userid=0,
        user_items=user_items,
        N=N_RECS,
        filter_already_liked_items=True
    )

if isinstance(ids, np.ndarray) and ids.ndim > 1:
    ids = ids[0]

implicit_results = []
for idx in ids:
    rec_app_id = app_index_map[idx]
    rec_title = game_title.get(rec_app_id)
    if rec_title:
        implicit_results.append({'title': rec_title})

del model, app_index_map, app_id_to_index_map, game_title, title_to_app_id_map, user_items
gc.collect()

# -----------------------------------------------------------------------------
# MODEL 4: Graph Neural Network (3-Hop Bipartite GNN)
# -----------------------------------------------------------------------------
del knn_script, sim_script, imf_script
gc.collect()

with torch.inference_mode():
    gnn_results = gnn_script.get_recommendations(input_games, top_k=N_RECS)

print("Successfully gathered list arrays:")
print(f" -> KNN Recs Count: {len(knn_results)}")
print(f" -> Similarity Recs Count: {len(sim_results)}")
print(f" -> Implicit ALS Recs Count: {len(implicit_results)}")
print(f" -> GNN Recs Count: {len(gnn_results)}")


# =============================================================================
# COMBINE PIPELINE ENGINE FUNCTIONS (BOTH JACCARD METHODS)
# =============================================================================
def game_key(title):
    return str(title).strip().casefold()

def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 0.0

RRF_K = 60
JACCARD_ALPHA = 0.20

def combine_recommendations(
    model_results,
    excluded=(),
    candidate_limit=100,
    top_n=10,
    rrf_k=None,
    weighting_mode="balanced",
    alpha=JACCARD_ALPHA
):
    k_val = RRF_K if rrf_k is None else rrf_k
    names = list(model_results)
    n = len(names)
    blocked = {game_key(g) for g in excluded}

    # 1. Deduplicate, exclude input games, and truncate all models to equal depth
    clean_lists = {}
    display_titles = {}
    for name, recommendations in model_results.items():
        seen = []
        for rec in recommendations:
            title = rec['title'] if isinstance(rec, dict) else rec
            key = game_key(title)
            if key not in blocked and key not in seen:
                seen.append(key)
                display_titles.setdefault(key, str(title).strip())
        clean_lists[name] = seen

    depth = min(candidate_limit, *(len(x) for x in clean_lists.values()))
    clean_lists = {name: x[:depth] for name, x in clean_lists.items()}
    rank_maps = {name: {key: pos for pos, key in enumerate(keys, start=1)}
                 for name, keys in clean_lists.items()}

    # 2. Full candidate pool 4x4 Jaccard overlap matrix (identical for both methods)
    overlap = pd.DataFrame(
        [[jaccard(clean_lists[a], clean_lists[b]) for b in names] for a in names],
        index=names, columns=names
    )

    # 3. Compute weights according to selected Jaccard scheme
    if weighting_mode == "inverse":
        # Previous method: penalizes agreement (rewards disagreement)
        raw_weights = {
            name: 1 / (1 + sum(overlap.loc[name, other] for other in names if other != name))
            for name in names
        }
        total_weight = sum(raw_weights.values())
        weights = {name: raw_weights[name] / total_weight for name in names}
    elif weighting_mode == "balanced":
        # New method: 80% equal weight + 20% modest reward for agreement
        agreement = {
            name: mean(overlap.loc[name, other] for other in names if other != name) if n > 1 else 0.0
            for name in names
        }
        total_agreement = sum(agreement.values())
        weights = {
            name: (1 - alpha) / n + alpha * agreement[name] / total_agreement if total_agreement else 1 / n
            for name in names
        }
    else:
        raise ValueError("weighting_mode must be 'inverse' or 'balanced'")

    # 4. Additive Reciprocal Rank Fusion (RRF)
    rows = []
    for key, title in display_titles.items():
        if not any(key in rank_maps[name] for name in names):
            continue
        score = sum(weights[name] / (k_val + rank_maps[name][key]) for name in names if key in rank_maps[name])
        row = {
            'Game': title,
            'Fusion score': score,
            'Models agreeing': sum(key in rank_maps[name] for name in names)
        }
        for name in names:
            row[f'{name} rank'] = rank_maps[name].get(key, None)
        rows.append(row)

    ranking = pd.DataFrame(rows).sort_values(
        ['Fusion score', 'Models agreeing', 'Game'],
        ascending=[False, False, True]
    ).head(top_n).reset_index(drop=True)
    ranking.index = (ranking.index + 1).astype('int64')
    ranking.index.name = 'Rank'

    rank_cols = [col for col in ranking.columns if col.endswith(' rank')]
    ranking[rank_cols] = ranking[rank_cols].astype('Int64')

    # 5. Top-N Jaccard similarity matrix including the Hybrid list (5x5)
    top_sets = {name: set(clean_lists[name][:top_n]) for name in names}
    top_sets['Hybrid'] = {game_key(g) for g in ranking['Game']}
    top_names = list(top_sets.keys())

    top_n_jaccard = pd.DataFrame(
        [[jaccard(top_sets[a], top_sets[b]) for b in top_names] for a in top_names],
        index=top_names, columns=top_names
    )
    top_n_jaccard['M_i'] = [
        mean(top_n_jaccard.loc[r, c] for c in top_names if c != r) for r in top_names
    ]

    return ranking, overlap, top_n_jaccard, weights


# =============================================================================
# RUN AND COMPARE BOTH JACCARD METHODS
# =============================================================================
model_results = {
    'KNN': knn_results,
    'CosineSimilarity': sim_results,
    'Implicit Matrix Factorization': implicit_results,
    'GNN': gnn_results
}

# Run Method 1: Previous (Inverse / Redundancy-Penalized Jaccard)
rank_prev, overlap_pool, jaccard_prev, weights_prev = combine_recommendations(
    model_results, excluded=input_games, candidate_limit=CANDIDATES_PER_MODEL,
    top_n=FINAL_TOP_N, weighting_mode="inverse"
)

# Run Method 2: New (Balanced Consensus-Rewarded Jaccard)
rank_new, _, jaccard_new, weights_new = combine_recommendations(
    model_results, excluded=input_games, candidate_limit=CANDIDATES_PER_MODEL,
    top_n=FINAL_TOP_N, weighting_mode="balanced"
)

print(f"\n{'='*75}")
print(f"SHARED CANDIDATE POOL 4x4 JACCARD MATRIX (@ {CANDIDATES_PER_MODEL})")
print('='*75)
print(overlap_pool.round(4).to_string())

print(f"\n{'='*75}")
print("1. PREVIOUS JACCARD METHOD (INVERSE WEIGHTING: 1 / (1 + SUM_J))")
print('='*75)
print("MODEL WEIGHTS:", {k: round(float(v), 4) for k, v in weights_prev.items()})
print(f"\nTOP {FINAL_TOP_N} JACCARD SIMILARITY MATRIX (INCLUDING HYBRID):")
print(jaccard_prev.round(4).to_string())
print(f"\nFINAL HYBRID TOP {FINAL_TOP_N} (PREVIOUS METHOD):")
print(rank_prev.to_string(float_format=lambda x: f'{x:.6f}'))

print(f"\n{'='*75}")
print("2. NEW JACCARD METHOD (BALANCED CONSENSUS: 80% EQUAL + 20% AGREEMENT)")
print('='*75)
print("MODEL WEIGHTS:", {k: round(float(v), 4) for k, v in weights_new.items()})
print(f"\nTOP {FINAL_TOP_N} JACCARD SIMILARITY MATRIX (INCLUDING HYBRID):")
print(jaccard_new.round(4).to_string())
print(f"\nFINAL HYBRID TOP {FINAL_TOP_N} (NEW METHOD):")
print(rank_new.to_string(float_format=lambda x: f'{x:.6f}'))

# Direct comparison summary
prev_hyb_games = set(rank_prev['Game'])
new_hyb_games = set(rank_new['Game'])
print(f"\n{'='*75}")
print("DIRECT COMPARISON SUMMARY")
print('='*75)
print(f"Jaccard overlap between Previous Hybrid Top {FINAL_TOP_N} and New Hybrid Top {FINAL_TOP_N}: {jaccard(prev_hyb_games, new_hyb_games):.4f}")
print(f"Hybrid mean Top-{FINAL_TOP_N} Jaccard with individual models (M_i): Previous = {jaccard_prev.loc['Hybrid', 'M_i']:.4f} vs. New = {jaccard_new.loc['Hybrid', 'M_i']:.4f}")


# FINAL HYBRID TOP 10
#                                Game  Fusion score  Models agreeing  KNN rank  CosineSimilarity rank  Implicit Matrix Factorization rank  GNN rank
# Rank                                                                                                                                             
# 1            FTL: Faster Than Light      0.013791                4         1                      1                                  31        18
# 2                     Monster Train      0.013421                4         2                      8                                  74         1
# 3                         Loop Hero      0.012654                4         7                     36                                  50         2
# 4     Disco Elysium - The Final Cut      0.011097                4        41                     31                                  27        26
# 5         The Witcher® 3: Wild Hunt      0.010835                3        16                      2                                   1      <NA>
# 6                 Vampire Survivors      0.010794                3        11                      5                                   2      <NA>
# 7                        Griftlands      0.010734                3         4                     15                                <NA>         3
# 8                       Inscryption      0.010302                3        10                      9                                   7      <NA>
# 9     The Binding of Isaac: Rebirth      0.010172                3         5                      3                                  19      <NA>
# 10                          XCOM® 2      0.010100                4        24                     34                                  30        74


#rrf_k =10
# 4x4 JACCARD OVERLAP MATRIX
#                                   KNN  CosineSimilarity  Implicit Matrix Factorization     GNN
# KNN                            1.0000            0.5873                         0.1299  0.1696
# CosineSimilarity               0.5873            1.0000                         0.1696  0.0929
# Implicit Matrix Factorization  0.1299            0.1696                         1.0000  0.0638
# GNN                            0.1696            0.0929                         0.0638  1.0000

# MODEL WEIGHTS: {'KNN': np.float64(0.2072), 'CosineSimilarity': np.float64(0.2113), 'Implicit Matrix Factorization': np.float64(0.2867), 'GNN': np.float64(0.2947)}

# FINAL HYBRID TOP 10
#                                Game  Fusion score  Models agreeing  KNN rank  CosineSimilarity rank  Implicit Matrix Factorization rank  GNN rank
# Rank                                                                                                                                             
# 1                     Monster Train      0.059215                4         2                      8                                  74         1
# 2            FTL: Faster Than Light      0.055567                4         1                      1                                  31        18
# 3         The Witcher® 3: Wild Hunt      0.051647                3        16                      2                                   1      <NA>
# 4                 Vampire Survivors      0.047850                3        11                      5                                   2      <NA>
# 5                         Loop Hero      0.046123                4         7                     36                                  50         2
# 6                        Griftlands      0.045925                3         4                     15                                <NA>         3
# 7     The Binding of Isaac: Rebirth      0.039956                3         5                      3                                  19      <NA>
# 8                       Inscryption      0.038349                3        10                      9                                   7      <NA>
# 9                         Grim Dawn      0.033756                3         6                     10                                  18      <NA>
# 10                       Wildermyth      0.029334                3         9                     32                                <NA>        12

#rrf_k=30
# 4x4 JACCARD OVERLAP MATRIX
#                                   KNN  CosineSimilarity  Implicit Matrix Factorization     GNN
# KNN                            1.0000            0.5873                         0.1299  0.1696
# CosineSimilarity               0.5873            1.0000                         0.1696  0.0929
# Implicit Matrix Factorization  0.1299            0.1696                         1.0000  0.0638
# GNN                            0.1696            0.0929                         0.0638  1.0000

# MODEL WEIGHTS: {'KNN': np.float64(0.2072), 'CosineSimilarity': np.float64(0.2113), 'Implicit Matrix Factorization': np.float64(0.2867), 'GNN': np.float64(0.2947)}

# FINAL HYBRID TOP 10
#                                Game  Fusion score  Models agreeing  KNN rank  CosineSimilarity rank  Implicit Matrix Factorization rank  GNN rank
# Rank                                                                                                                                             
# 1            FTL: Faster Than Light      0.024342                4         1                      1                                  31        18
# 2                     Monster Train      0.024301                4         2                      8                                  74         1
# 3                         Loop Hero      0.021597                4         7                     36                                  50         2
# 4         The Witcher® 3: Wild Hunt      0.020358                3        16                      2                                   1      <NA>
# 5                 Vampire Survivors      0.020052                3        11                      5                                   2      <NA>
# 6                        Griftlands      0.019722                3         4                     15                                <NA>         3
# 7                       Inscryption      0.018348                3        10                      9                                   7      <NA>
# 8     The Binding of Isaac: Rebirth      0.018175                3         5                      3                                  19      <NA>
# 9                         Grim Dawn      0.017012                3         6                     10                                  18      <NA>
# 10    Disco Elysium - The Final Cut      0.016676                4        41                     31                                  27        26

#rrf_k = 60:
# 4x4 JACCARD OVERLAP MATRIX
#                                   KNN  CosineSimilarity  Implicit Matrix Factorization     GNN
# KNN                            1.0000            0.5873                         0.1299  0.1696
# CosineSimilarity               0.5873            1.0000                         0.1696  0.0929
# Implicit Matrix Factorization  0.1299            0.1696                         1.0000  0.0638
# GNN                            0.1696            0.0929                         0.0638  1.0000

# MODEL WEIGHTS: {'KNN': np.float64(0.2072), 'CosineSimilarity': np.float64(0.2113), 'Implicit Matrix Factorization': np.float64(0.2867), 'GNN': np.float64(0.2947)}

# FINAL HYBRID TOP 10
#                                Game  Fusion score  Models agreeing  KNN rank  CosineSimilarity rank  Implicit Matrix Factorization rank  GNN rank
# Rank                                                                                                                                             
# 1            FTL: Faster Than Light      0.013791                4         1                      1                                  31        18
# 2                     Monster Train      0.013421                4         2                      8                                  74         1
# 3                         Loop Hero      0.012654                4         7                     36                                  50         2
# 4     Disco Elysium - The Final Cut      0.011097                4        41                     31                                  27        26
# 5         The Witcher® 3: Wild Hunt      0.010835                3        16                      2                                   1      <NA>
# 6                 Vampire Survivors      0.010794                3        11                      5                                   2      <NA>
# 7                        Griftlands      0.010734                3         4                     15                                <NA>         3
# 8                       Inscryption      0.010302                3        10                      9                                   7      <NA>
# 9     The Binding of Isaac: Rebirth      0.010172                3         5                      3                                  19      <NA>
# 10                          XCOM® 2      0.010100                4        24                     34                                  30        74

#rrf_k = 100:
# 4x4 JACCARD OVERLAP MATRIX
#                                   KNN  CosineSimilarity  Implicit Matrix Factorization     GNN
# KNN                            1.0000            0.5873                         0.1299  0.1696
# CosineSimilarity               0.5873            1.0000                         0.1696  0.0929
# Implicit Matrix Factorization  0.1299            0.1696                         1.0000  0.0638
# GNN                            0.1696            0.0929                         0.0638  1.0000

# MODEL WEIGHTS: {'KNN': np.float64(0.2072), 'CosineSimilarity': np.float64(0.2113), 'Implicit Matrix Factorization': np.float64(0.2867), 'GNN': np.float64(0.2947)}

# FINAL HYBRID TOP 10
#                                Game  Fusion score  Models agreeing  KNN rank  CosineSimilarity rank  Implicit Matrix Factorization rank  GNN rank
# Rank                                                                                                                                             
# 1            FTL: Faster Than Light      0.008830                4         1                      1                                  31        18
# 2                     Monster Train      0.008554                4         2                      8                                  74         1
# 3                         Loop Hero      0.008291                4         7                     36                                  50         2
# 4     Disco Elysium - The Final Cut      0.007680                4        41                     31                                  27        26
# 5                           XCOM® 2      0.007148                4        24                     34                                  30        74
# 6                      For The King      0.006981                4         8                     24                                  54        97
# 7         The Witcher® 3: Wild Hunt      0.006697                3        16                      2                                   1      <NA>
# 8                        Griftlands      0.006691                3         4                     15                                <NA>         3
# 9                 Vampire Survivors      0.006690                3        11                      5                                   2      <NA>
# 10                      Inscryption      0.006502                3        10                      9                                   7      <NA>