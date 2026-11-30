import sys
import os
import pickle

import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix

import FinalKNNMethod as knn_mod
import FinalSimilarityMatrixMethod as sim_mod
import FinalIMFMethod as imf_mod
import FinalGNNMethod as gnn_mod
import Combined4Models
from Combined4Models import combine_recommendations


def _chunked_sage_conv(conv_layer, x_tuple, edge_index, num_target_nodes, chunk_size=2_000_000):
    """Runs SAGEConv in edge chunks to prevent 30M-edge scatter_add RuntimeError: bad allocation."""
    x_src, x_dst = x_tuple
    device = x_src.device
    hidden_dim = x_src.size(1)

    aggr_sum = torch.zeros((num_target_nodes, hidden_dim), device=device)
    deg = torch.zeros((num_target_nodes, 1), device=device)

    num_edges = edge_index.size(1)
    for start in range(0, num_edges, chunk_size):
        src_idx = edge_index[0, start : start + chunk_size]
        dst_idx = edge_index[1, start : start + chunk_size]

        aggr_sum.index_add_(0, dst_idx, x_src[src_idx])
        deg.index_add_(0, dst_idx, torch.ones((src_idx.size(0), 1), device=device))

    mean_aggr = aggr_sum / deg.clamp(min=1.0)
    out = conv_layer.lin_l(mean_aggr)
    if getattr(conv_layer, "root_weight", False) and hasattr(conv_layer, "lin_r"):
        out = out + conv_layer.lin_r(x_dst)
    return out


def load_gnn_artifacts():
    """Loads the trained GNN and computes final game embeddings in memory-safe chunks."""
    if not os.path.exists(gnn_mod.MODEL_FILE) or not os.path.exists(gnn_mod.MAPPINGS_FILE):
        gnn_mod.train_and_save_artifacts()

    with open(gnn_mod.MAPPINGS_FILE, "rb") as f:
        mappings = pickle.load(f)

    device = getattr(gnn_mod, "DEVICE", torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    num_apps = mappings["num_apps"]

    model = gnn_mod.SimpleBipartiteGNN(hidden_dim=gnn_mod.EMBEDDING_DIM).to(device)
    checkpoint = torch.load(gnn_mod.MODEL_FILE, map_location=device)
    emb_rows = checkpoint["user_emb_state_dict"]["weight"].shape[0]

    user_emb = torch.nn.Embedding(emb_rows, gnn_mod.EMBEDDING_DIM).to(device)
    game_emb = torch.nn.Embedding(num_apps, gnn_mod.EMBEDDING_DIM).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    user_emb.load_state_dict(checkpoint["user_emb_state_dict"])
    game_emb.load_state_dict(checkpoint["game_emb_state_dict"])
    model.eval()

    train_edges = mappings["train_edge_index"].to(device)
    rev_edges = train_edges.flip(0)
    inverse_app_map = {v: k for k, v in mappings["app_map"].items()}

    num_u_nodes = user_emb.weight.size(0)
    num_g_nodes = game_emb.weight.size(0)

    # Chunked 3-hop forward pass (uses < 100MB RAM instead of crashing on 30.8M edges)
    with torch.no_grad():
        u_0 = user_emb.weight
        g_0 = game_emb.weight

        g_1 = _chunked_sage_conv(model.conv1_u2g, (u_0, g_0), train_edges, num_g_nodes).relu()
        u_1 = _chunked_sage_conv(model.conv1_g2u, (g_0, u_0), rev_edges, num_u_nodes).relu()

        g_2 = _chunked_sage_conv(model.conv2_u2g, (u_1, g_1), train_edges, num_g_nodes).relu()
        u_2 = _chunked_sage_conv(model.conv2_g2u, (g_1, u_1), rev_edges, num_u_nodes).relu()

        g_3 = _chunked_sage_conv(model.conv3_u2g, (u_2, g_2), train_edges, num_g_nodes).relu()

        all_game_embeddings = ((g_1 + g_2 + g_3) / 3.0).detach()

    # Free large tensors from RAM immediately
    del train_edges, rev_edges, user_emb
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "model": model,
        "all_game_embeddings": all_game_embeddings,
        "base_game_weights": game_emb.weight.detach(),
        "mappings": mappings,
        "inverse_app_map": inverse_app_map,
        "device": device,
    }


def load_gnn_artifacts():
    """Loads cached LightGCN embeddings and lightweight game mappings (< 300 KB total)."""
    cache_file = getattr(gnn_mod, "CACHE_FILE", "gnn_cached_embs.pt")
    cache = torch.load(cache_file, map_location="cpu", weights_only=False)

    all_game_embeddings = cache["all_game_embeddings"]
    norm_game_embeddings = torch.nn.functional.normalize(all_game_embeddings, p=2, dim=-1)
    game_deg = cache["game_deg"]

    mappings = {
        "app_map": cache["app_map"],
        "title_to_app_id": cache["title_to_app_id"],
        "app_id_to_title": cache["app_id_to_title"],
        "num_apps": cache["num_apps"],
    }
    inverse_app_map = {v: k for k, v in mappings["app_map"].items()}

    return {
        "all_game_embeddings": all_game_embeddings,
        "norm_game_embeddings": norm_game_embeddings,
        "game_deg": game_deg,
        "mappings": mappings,
        "inverse_app_map": inverse_app_map,
    }


def predict_gnn_fast(gnn_ctx, input_game_names, top_k=100):
    """Sub-millisecond cold-start LightGCN inference matching FinalGNNImproved.py."""
    mappings = gnn_ctx["mappings"]
    app_map = mappings["app_map"]
    title_to_app_id = mappings["title_to_app_id"]
    app_id_to_title = mappings["app_id_to_title"]
    num_apps = mappings["num_apps"]

    played_game_indices = set()
    for game_name in input_game_names:
        clean_name = str(game_name).strip().lower()
        raw_id = title_to_app_id.get(clean_name)
        if raw_id is not None and raw_id in app_map:
            played_game_indices.add(app_map[raw_id])

    if not played_game_indices:
        return []

    played_list = sorted(played_game_indices)
    all_game_embeddings = gnn_ctx["all_game_embeddings"]
    norm_game_embeddings = gnn_ctx["norm_game_embeddings"]
    game_deg = gnn_ctx["game_deg"][played_list] + 1.0

    with torch.no_grad():
        new_user_deg = float(len(played_list))
        edge_norm = (new_user_deg ** -0.5) * game_deg.pow(-0.5)
        target_user_vector = (edge_norm.unsqueeze(1) * all_game_embeddings[played_list]).sum(dim=0)
        target_user_vector = torch.nn.functional.normalize(target_user_vector, p=2, dim=-1)

        scores = torch.matmul(norm_game_embeddings, target_user_vector)
        scores[played_list] = -float("inf")

        k = min(top_k, num_apps)
        top_indices = torch.topk(scores, k=k).indices.tolist()

    results = []
    for idx in top_indices:
        original_app_id = gnn_ctx["inverse_app_map"][idx]
        title = app_id_to_title.get(original_app_id)
        if title:
            results.append({"title": title})

    return results

def evaluate_hybrid_jaccard_80_20(
    australian_csv_path,
    model_pkl_path=r"implicit_mf_model.pkl",
    candidates_per_model=100,
    top_k=10,
    min_user_games=5,      # Minimum number of games a user must have played to be included in the evaluation
    max_users=1000,        # Set to None to evaluate every eligible user
    only_played=True,      # True = keep only games where playtime_forever > 0
    seed=42
):
    rng = np.random.default_rng(seed)

    # 1. Load IMF model & mappings ONCE
    imf_mod.MODEL_PATH = model_pkl_path
    imf_model, _, _, app_index_map, app_id_to_index_map, game_title, title_to_app_id_map = imf_mod.implicit_mf()
    gnn_ctx = load_gnn_artifacts()

    # 2. Build valid title sets for each model
    knn_titles = set(knn_mod.df["title"].astype(str).str.lower().str.strip())
    sim_titles = set(sim_mod.df["title"].astype(str).str.lower().str.strip())
    imf_titles = {
        str(game_title[aid]).strip().lower()
        for aid in app_id_to_index_map
        if aid in game_title and pd.notna(game_title[aid])
    }

    gnn_mappings = gnn_ctx["mappings"]
    gnn_titles = {
        str(gnn_mappings["app_id_to_title"][aid]).strip().lower()
        for aid in gnn_mappings["app_map"]
        if aid in gnn_mappings["app_id_to_title"] and pd.notna(gnn_mappings["app_id_to_title"][aid])
    }
    # Common catalog across all 3 models so every model can generate candidates & be scored fairly
    common_titles = knn_titles & sim_titles & imf_titles

    # 3. Load and filter Australian user interactions
    interactions = pd.read_csv(australian_csv_path)

    if only_played and "playtime_forever" in interactions.columns:
        interactions = interactions[interactions["playtime_forever"] > 0]

    interactions = interactions.drop_duplicates(subset=["user_id", "item_name"])
    interactions["norm_title"] = interactions["item_name"].astype(str).str.lower().str.strip()
    interactions = interactions[interactions["norm_title"].isin(common_titles)]

    # 4. Group games per user
    user_groups = {
        uid: grp["item_name"].tolist()
        for uid, grp in interactions.groupby("user_id")
        if len(grp) >= min_user_games
    }

    eligible_users = list(user_groups.keys())
    if max_users and len(eligible_users) > max_users:
        eligible_users = list(rng.choice(eligible_users, size=max_users, replace=False))

    print(f"Evaluating Jaccard Hybrid (and all 4 base models) on {len(eligible_users)} users (80/20 split, Top-{top_k})...")

    # Track metrics for Hybrid + each individual model on the exact same users
    model_names = ["Jaccard Hybrid RRF", "KNN", "CosineSimilarity", "Implicit MF", "GNN"]
    metrics = {m: {"hits": [], "precision": [], "recall": [], "ndcg": []} for m in model_names}
    avg_weights = {"KNN": [], "CosineSimilarity": [], "Implicit Matrix Factorization": [], "GNN": []}

    def record_metrics(model_key, rec_titles, test_set):
        hit_vec = [1 if t in test_set else 0 for t in rec_titles[:top_k]]
        num_hits = sum(hit_vec)

        metrics[model_key]["hits"].append(1.0 if num_hits > 0 else 0.0)
        metrics[model_key]["precision"].append(num_hits / top_k)
        metrics[model_key]["recall"].append(num_hits / len(test_set))

        dcg = sum(rel / np.log2(i + 2) for i, rel in enumerate(hit_vec))
        idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(test_set), top_k)))
        metrics[model_key]["ndcg"].append(dcg / idcg if idcg > 0 else 0.0)

    # 5. Perform 80/20 split per user
    for uid in eligible_users:
        games = np.array(user_groups[uid])
        shuffled = rng.permutation(games)

        split_idx = max(1, int(len(shuffled) * 0.8))
        train_games = shuffled[:split_idx].tolist()
        test_games = {g.lower().strip() for g in shuffled[split_idx:]}

        if not test_games:
            continue

        # --- Model 1 (KNN) ---
        _, knn_results = knn_mod.recommend_games_knn(train_games, knn_mod.df, top_n=candidates_per_model)
        if not isinstance(knn_results, list):
            knn_results = []

        # --- Model 2 (Cosine Similarity) ---
        _, sim_results = sim_mod.recommend_games(train_games, sim_mod.df, top_n=candidates_per_model)
        if not isinstance(sim_results, list):
            sim_results = []

        # --- Model 3 (Implicit MF) ---
        valid_app_ids = [
            title_to_app_id_map[g.strip().lower()]
            for g in train_games
            if g.strip().lower() in title_to_app_id_map
            and title_to_app_id_map[g.strip().lower()] in app_id_to_index_map
        ]

        implicit_results = []
        if valid_app_ids:
            cols = [app_id_to_index_map[aid] for aid in valid_app_ids]
            rows = [0] * len(cols)
            data = [1.0] * len(cols)
            user_items = csr_matrix((data, (rows, cols)), shape=(1, imf_model.item_factors.shape[0]))

            try:
                ids, _ = imf_model.recommend(
                    userid=0,
                    user_items=user_items,
                    N=candidates_per_model,
                    filter_already_liked_items=True,
                    recalculate_user=True
                )
            except TypeError:
                ids, _ = imf_model.recommend(
                    userid=0,
                    user_items=user_items,
                    N=candidates_per_model,
                    filter_already_liked_items=True
                )

            if isinstance(ids, np.ndarray) and ids.ndim > 1:
                ids = ids[0]

            for idx in ids:
                rec_title = game_title.get(app_index_map[idx])
                if rec_title:
                    implicit_results.append({"title": rec_title})

        # --- Model 4 (GNN) ---
        gnn_results = predict_gnn_fast(gnn_ctx, train_games, top_k=candidates_per_model)

        # Skip user if none of the models returned candidates
        if not (knn_results or sim_results or implicit_results or gnn_results):
            continue

        # --- Combine via Jaccard-Weighted RRF ---
        model_results = {
            "KNN": knn_results,
            "CosineSimilarity": sim_results,
            "Implicit Matrix Factorization": implicit_results,
            "GNN": gnn_results,
        }
        ranking_df, _, weights = combine_recommendations(model_results, top_n=top_k)

        for k, v in weights.items():
            avg_weights[k].append(v)

        # Extract Top-K titles for Hybrid and each standalone model
        hybrid_titles = [str(t).lower().strip() for t in ranking_df["Game"].tolist()]
        knn_top_titles = [r["title"].lower().strip() for r in knn_results[:top_k]]
        sim_top_titles = [r["title"].lower().strip() for r in sim_results[:top_k]]
        imf_top_titles = [r["title"].lower().strip() for r in implicit_results[:top_k]]
        gnn_top_titles = [r["title"].lower().strip() for r in gnn_results[:top_k]]

        record_metrics("Jaccard Hybrid RRF", hybrid_titles, test_games)
        record_metrics("KNN", knn_top_titles, test_games)
        record_metrics("CosineSimilarity", sim_top_titles, test_games)
        record_metrics("Implicit MF", imf_top_titles, test_games)
        record_metrics("GNN", gnn_top_titles, test_games)

    # 6. Print Side-by-Side Comparison Table
    summary_rows = []
    for m in model_names:
        summary_rows.append({
            "Model": m,
            "Users Evaluated": len(metrics[m]["hits"]),
            f"HitRate@{top_k}": round(float(np.mean(metrics[m]["hits"])), 4),
            f"Precision@{top_k}": round(float(np.mean(metrics[m]["precision"])), 4),
            f"Recall@{top_k}": round(float(np.mean(metrics[m]["recall"])), 4),
            f"NDCG@{top_k}": round(float(np.mean(metrics[m]["ndcg"])), 4),
        })

    results_df = pd.DataFrame(summary_rows)
    print("\n" + "=" * 80)
    print("80/20 BENCHMARK: JACCARD HYBRID RRF VS. INDIVIDUAL MODELS")
    print("=" * 80)
    print(results_df.to_string(index=False))

    print("\nAverage Jaccard Independence Weights Across Users:")
    for k, vals in avg_weights.items():
        if vals:
            print(f" - {k}: {np.mean(vals):.4f}")

    return results_df


if __name__ == "__main__":
    evaluate_hybrid_jaccard_80_20(
        australian_csv_path=r"australian_users_items_filtered.csv",
        model_pkl_path=r"implicit_mf_model.pkl",
        candidates_per_model=100,
        top_k=10,
        min_user_games=10,
        max_users=1000,
        only_played=True
    )

#HitRate@10: Out of 1000 users, 0.75 means 750 users had at least one of their hidden games recommended in the top 10.
#Precision@10: On average, 0.15 of the top 10 recommendations were matched to the hidden games across all users.
#Recall@10: On average, 0.30 of the hidden games were successfully recommended in the top 10 across all users.
#NormalizedDiscountedCumulativeGain@10: Measures ranking quality, with 1.0 being perfect ranking. Higher values mean the matched games appeared closer to Rank #1.


#Results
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
# Loading saved model and metadata from disk...
# Evaluating Jaccard Hybrid (and all 4 base models) on 1000 users (80/20 split, Top-10)...

# ================================================================================
# 80/20 BENCHMARK: JACCARD HYBRID RRF VS. INDIVIDUAL MODELS
# ================================================================================
#              Model  Users Evaluated  HitRate@10  Precision@10  Recall@10  NDCG@10
# Jaccard Hybrid RRF             1000       0.498        0.0658     0.1430   0.1247
#                KNN             1000       0.238        0.0261     0.0614   0.0507
#   CosineSimilarity             1000       0.518        0.0700     0.1483   0.1426
#        Implicit MF             1000       0.567        0.0854     0.1584   0.1465
#                GNN             1000       0.307        0.0368     0.0712   0.0588

# Average Jaccard Independence Weights Across Users:
#  - KNN: 0.2220
#  - CosineSimilarity: 0.2186
#  - Implicit Matrix Factorization: 0.2634
#  - GNN: 0.2959

#-----------------------------------------------------------------------------------
#Changing minimum games played
#-----------------------------------------------------------------------------------
#for min 10 games
# ================================================================================
# 80/20 BENCHMARK: JACCARD HYBRID RRF VS. INDIVIDUAL MODELS
# ================================================================================
#              Model  Users Evaluated  HitRate@10  Precision@10  Recall@10  NDCG@10
# Jaccard Hybrid RRF             1000       0.579        0.0820     0.1410   0.1323
#                KNN             1000       0.281        0.0324     0.0572   0.0503
#   CosineSimilarity             1000       0.561        0.0775     0.1317   0.1406
#        Implicit MF             1000       0.626        0.0997     0.1544   0.1491
#                GNN             1000       0.338        0.0439     0.0702   0.0655

# Average Jaccard Independence Weights Across Users:
#  - KNN: 0.2231
#  - CosineSimilarity: 0.2200
#  - Implicit Matrix Factorization: 0.2595
#  - GNN: 0.2974

#for min 15 games
# ================================================================================
# 80/20 BENCHMARK: JACCARD HYBRID RRF VS. INDIVIDUAL MODELS
# ================================================================================
#              Model  Users Evaluated  HitRate@10  Precision@10  Recall@10  NDCG@10
# Jaccard Hybrid RRF             1000       0.593        0.0886     0.1328   0.1312
#                KNN             1000       0.265        0.0308     0.0465   0.0462
#   CosineSimilarity             1000       0.595        0.0835     0.1242   0.1410
#        Implicit MF             1000       0.699        0.1139     0.1583   0.1623
#                GNN             1000       0.355        0.0478     0.0666   0.0654

# Average Jaccard Independence Weights Across Users:
#  - KNN: 0.2239
#  - CosineSimilarity: 0.2202
#  - Implicit Matrix Factorization: 0.2575
#  - GNN: 0.2984

#for min 20 games
# ================================================================================
# 80/20 BENCHMARK: JACCARD HYBRID RRF VS. INDIVIDUAL MODELS
# ================================================================================
#              Model  Users Evaluated  HitRate@10  Precision@10  Recall@10  NDCG@10
# Jaccard Hybrid RRF             1000       0.637        0.0935     0.1200   0.1281
#                KNN             1000       0.284        0.0329     0.0426   0.0450
#   CosineSimilarity             1000       0.621        0.0926     0.1174   0.1388
#        Implicit MF             1000       0.740        0.1273     0.1562   0.1693
#                GNN             1000       0.386        0.0492     0.0618   0.0638

# Average Jaccard Independence Weights Across Users:
#  - KNN: 0.2241
#  - CosineSimilarity: 0.2205
#  - Implicit Matrix Factorization: 0.2559
#  - GNN: 0.2995

#25 games
# ================================================================================
# 80/20 BENCHMARK: JACCARD HYBRID RRF VS. INDIVIDUAL MODELS
# ================================================================================
#              Model  Users Evaluated  HitRate@10  Precision@10  Recall@10  NDCG@10
# Jaccard Hybrid RRF             1000       0.671        0.1011     0.1143   0.1292
#                KNN             1000       0.318        0.0370     0.0417   0.0469
#   CosineSimilarity             1000       0.660        0.0962     0.1109   0.1380
#        Implicit MF             1000       0.786        0.1458     0.1591   0.1877
#                GNN             1000       0.421        0.0556     0.0608   0.0648

# Average Jaccard Independence Weights Across Users:
#  - KNN: 0.2245
#  - CosineSimilarity: 0.2208
#  - Implicit Matrix Factorization: 0.2541
#  - GNN: 0.3006

#minimum 50 games
# ================================================================================
# 80/20 BENCHMARK: JACCARD HYBRID RRF VS. INDIVIDUAL MODELS
# ================================================================================
#              Model  Users Evaluated  HitRate@10  Precision@10  Recall@10  NDCG@10
# Jaccard Hybrid RRF             1000       0.766        0.1329     0.0978   0.1476
#                KNN             1000       0.383        0.0476     0.0350   0.0559
#   CosineSimilarity             1000       0.757        0.1267     0.0939   0.1505
#        Implicit MF             1000       0.890        0.2019     0.1480   0.2309
#                GNN             1000       0.512        0.0723     0.0529   0.0770

# Average Jaccard Independence Weights Across Users:
#  - KNN: 0.2247
#  - CosineSimilarity: 0.2213
#  - Implicit Matrix Factorization: 0.2518
#  - GNN: 0.3023




#------------------------------------------------------------------------------------------------
#Changing RRF_K for minimum 10 games played
#------------------------------------------------------------------------------------------------

#RRF_K = 10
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
# Loading saved model and metadata from disk...
# Evaluating Jaccard Hybrid (and all 4 base models) on 1000 users (80/20 split, Top-10)...

# ================================================================================
# 80/20 BENCHMARK: JACCARD HYBRID RRF VS. INDIVIDUAL MODELS
# ================================================================================
#              Model  Users Evaluated  HitRate@10  Precision@10  Recall@10  NDCG@10
# Jaccard Hybrid RRF             1000       0.589        0.0887     0.1467   0.1439
#                KNN             1000       0.281        0.0324     0.0572   0.0503
#   CosineSimilarity             1000       0.561        0.0775     0.1317   0.1406
#        Implicit MF             1000       0.626        0.0997     0.1544   0.1491
#                GNN             1000       0.338        0.0439     0.0702   0.0655

# Average Jaccard Independence Weights Across Users:
#  - KNN: 0.2231
#  - CosineSimilarity: 0.2200
#  - Implicit Matrix Factorization: 0.2595
#  - GNN: 0.2974


#rrf_k = 30:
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
# Loading saved model and metadata from disk...
# Evaluating Jaccard Hybrid (and all 4 base models) on 1000 users (80/20 split, Top-10)...

# ================================================================================
# 80/20 BENCHMARK: JACCARD HYBRID RRF VS. INDIVIDUAL MODELS
# ================================================================================
#              Model  Users Evaluated  HitRate@10  Precision@10  Recall@10  NDCG@10
# Jaccard Hybrid RRF             1000       0.587        0.0859     0.1437   0.1414
#                KNN             1000       0.281        0.0324     0.0572   0.0503
#   CosineSimilarity             1000       0.561        0.0775     0.1317   0.1406
#        Implicit MF             1000       0.626        0.0997     0.1544   0.1491
#                GNN             1000       0.338        0.0439     0.0702   0.0655

# Average Jaccard Independence Weights Across Users:
#  - KNN: 0.2231
#  - CosineSimilarity: 0.2200
#  - Implicit Matrix Factorization: 0.2595
#  - GNN: 0.2974

#rrf_k=60:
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
# Loading saved model and metadata from disk...
# Evaluating Jaccard Hybrid (and all 4 base models) on 1000 users (80/20 split, Top-10)...

# ================================================================================
# 80/20 BENCHMARK: JACCARD HYBRID RRF VS. INDIVIDUAL MODELS
# ================================================================================
#              Model  Users Evaluated  HitRate@10  Precision@10  Recall@10  NDCG@10
# Jaccard Hybrid RRF             1000       0.579        0.0820     0.1410   0.1323
#                KNN             1000       0.281        0.0324     0.0572   0.0503
#   CosineSimilarity             1000       0.561        0.0775     0.1317   0.1406
#        Implicit MF             1000       0.626        0.0997     0.1544   0.1491
#                GNN             1000       0.338        0.0439     0.0702   0.0655

# Average Jaccard Independence Weights Across Users:
#  - KNN: 0.2231
#  - CosineSimilarity: 0.2200
#  - Implicit Matrix Factorization: 0.2595
#  - GNN: 0.2974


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

# ================================================================================
# 80/20 BENCHMARK: JACCARD HYBRID RRF VS. INDIVIDUAL MODELS
# ================================================================================
#              Model  Users Evaluated  HitRate@10  Precision@10  Recall@10  NDCG@10
# Jaccard Hybrid RRF             1000       0.579        0.0820     0.1410   0.1323
#                KNN             1000       0.281        0.0324     0.0572   0.0503
#   CosineSimilarity             1000       0.561        0.0775     0.1317   0.1406
#        Implicit MF             1000       0.626        0.0997     0.1544   0.1491
#                GNN             1000       0.338        0.0439     0.0702   0.0655

# Average Jaccard Independence Weights Across Users:
#  - KNN: 0.2231
#  - CosineSimilarity: 0.2200
#  - Implicit Matrix Factorization: 0.2595
#  - GNN: 0.2974