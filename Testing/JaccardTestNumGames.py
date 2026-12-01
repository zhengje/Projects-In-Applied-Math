import os
from statistics import mean

import numpy as np
import pandas as pd
import torch
from scipy.sparse import csr_matrix

import FinalKNNMethod as knn_mod
import FinalSimilarityMatrixMethod as sim_mod
import FinalIMFMethod as imf_mod
import FinalGNNMethod as gnn_mod


# =============================================================================
# 1. FAST GNN ARTIFACT LOADER & INFERENCE
# =============================================================================
def load_gnn_artifacts():
    """Loads cached LightGCN embeddings and lightweight game mappings."""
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
    """Sub-millisecond cold-start LightGCN inference."""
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


def get_four_model_candidates(
    input_games,
    imf_model,
    app_index_map,
    app_id_to_index_map,
    game_title,
    title_to_app_id_map,
    gnn_ctx,
    candidates_per_model=100,
):
    """Fetches candidate lists from KNN, CosineSimilarity, IMF, and GNN."""
    _, knn_results = knn_mod.recommend_games_knn(input_games, knn_mod.df, top_n=candidates_per_model)
    if not isinstance(knn_results, list):
        knn_results = []

    _, sim_results = sim_mod.recommend_games(input_games, sim_mod.df, top_n=candidates_per_model)
    if not isinstance(sim_results, list):
        sim_results = []

    valid_app_ids = [
        title_to_app_id_map[g.strip().lower()]
        for g in input_games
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
                recalculate_user=True,
            )
        except TypeError:
            ids, _ = imf_model.recommend(
                userid=0,
                user_items=user_items,
                N=candidates_per_model,
                filter_already_liked_items=True,
            )

        if isinstance(ids, np.ndarray) and ids.ndim > 1:
            ids = ids[0]

        for idx in ids:
            rec_title = game_title.get(app_index_map[idx])
            if rec_title:
                implicit_results.append({"title": rec_title})

    gnn_results = predict_gnn_fast(gnn_ctx, input_games, top_k=candidates_per_model)

    return {
        "KNN": knn_results,
        "CosineSimilarity": sim_results,
        "Implicit Matrix Factorization": implicit_results,
        "GNN": gnn_results,
    }


# =============================================================================
# 2. DUAL JACCARD FUSION ENGINE (PREVIOUS INVERSE VS. NEW BALANCED)
# =============================================================================
def _jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 0.0


def fuse_both_jaccard_modes(
    model_results,
    excluded=(),
    candidate_limit=100,
    top_k=10,
    rrf_k=10,
    alpha=0.20,
):
    """Computes both Inverse-Jaccard RRF and Balanced-Jaccard RRF on identical candidates."""
    names = list(model_results)
    n = len(names)
    blocked = {str(g).strip().casefold() for g in excluded}

    clean_lists = {}
    display_titles = {}
    for name, recs in model_results.items():
        seen = []
        for rec in recs:
            title = rec["title"] if isinstance(rec, dict) else rec
            key = str(title).strip().casefold()
            if key and key not in blocked and key not in seen:
                seen.append(key)
                display_titles.setdefault(key, str(title).strip())
        clean_lists[name] = seen

    non_empty = [len(v) for v in clean_lists.values() if v]
    depth = min(candidate_limit, *non_empty) if non_empty else 0
    clean_lists = {name: v[:depth] for name, v in clean_lists.items()}
    rank_maps = {name: {k: pos for pos, k in enumerate(keys, 1)} for name, keys in clean_lists.items()}

    pool_jaccard = pd.DataFrame(
        [[_jaccard(clean_lists[a], clean_lists[b]) for b in names] for a in names],
        index=names,
        columns=names,
    )

    # Method 1 (Previous): Inverse Jaccard weighting -> 1 / (1 + sum_j)
    raw_inv = {
        name: 1.0 / (1.0 + sum(pool_jaccard.loc[name, other] for other in names if other != name))
        for name in names
    }
    inv_total = sum(raw_inv.values())
    weights_prev = {name: raw_inv[name] / inv_total for name in names}

    # Method 2 (New): Balanced Consensus weighting -> (1 - alpha)/n + alpha * mean_j / total
    agreement = {
        name: mean(pool_jaccard.loc[name, other] for other in names if other != name) if n > 1 else 0.0
        for name in names
    }
    agr_total = sum(agreement.values())
    weights_new = {
        name: (1.0 - alpha) / n + alpha * agreement[name] / agr_total if agr_total > 0 else 1.0 / n
        for name in names
    }

    def _score_and_rank(weights):
        scored = []
        for key, title in display_titles.items():
            score = sum(weights[m] / (rrf_k + rank_maps[m][key]) for m in names if key in rank_maps[m])
            if score > 0:
                agree = sum(key in rank_maps[m] for m in names)
                scored.append((score, agree, title, key))
        scored.sort(key=lambda x: (-x[0], -x[1], x[2]))

        top_keys = [x[3] for x in scored[:top_k]]
        top_sets = {m: set(clean_lists[m][:top_k]) for m in names}
        top_sets["Hybrid"] = set(top_keys)
        top_names = list(top_sets.keys())

        top_j_matrix = pd.DataFrame(
            [[_jaccard(top_sets[a], top_sets[b]) for b in top_names] for a in top_names],
            index=top_names,
            columns=top_names,
        )
        top_j_matrix["M_i"] = [
            mean(top_j_matrix.loc[r, c] for c in top_names if c != r) for r in top_names
        ]

        return top_keys, top_j_matrix

    prev_keys, prev_top_j_mat = _score_and_rank(weights_prev)
    new_keys, new_top_j_mat = _score_and_rank(weights_new)

    return {
        "prev_titles": prev_keys,
        "new_titles": new_keys,
        "weights_prev": weights_prev,
        "weights_new": weights_new,
        "prev_top_j_mat": prev_top_j_mat,
        "new_top_j_mat": new_top_j_mat,
    }


# =============================================================================
# 3. SWEEP OVER MIN_USER_GAMES = [10, 20, 30, 40, 50]
# =============================================================================
def evaluate_min_games_sweep(
    australian_csv_path=r"australian_users_items_filtered.csv",
    model_pkl_path=r"implicit_mf_model.pkl",
    min_games_grid=None,
    candidates_per_model=100,
    top_k=10,
    rrf_k=10,
    alpha=0.20,
    max_users=1000,
    only_played=True,
    seed=42,
):
    if min_games_grid is None:
        min_games_grid = [10, 20, 30, 40, 50]

    # 1. Load IMF & GNN models ONCE
    imf_mod.MODEL_PATH = model_pkl_path
    imf_model, _, _, app_index_map, app_id_to_index_map, game_title, title_to_app_id_map = imf_mod.implicit_mf()
    gnn_ctx = load_gnn_artifacts()

    # 2. Build common catalog ONCE
    knn_titles = set(knn_mod.df["title"].astype(str).str.lower().str.strip())
    sim_titles = set(sim_mod.df["title"].astype(str).str.lower().str.strip())
    imf_titles = {
        str(game_title[aid]).strip().lower()
        for aid in app_id_to_index_map
        if aid in game_title and pd.notna(game_title[aid])
    }
    common_titles = knn_titles & sim_titles & imf_titles

    # 3. Load and filter interactions ONCE
    interactions = pd.read_csv(australian_csv_path)
    if only_played and "playtime_forever" in interactions.columns:
        interactions = interactions[interactions["playtime_forever"] > 0]

    interactions = interactions.drop_duplicates(subset=["user_id", "item_name"])
    interactions["norm_title"] = interactions["item_name"].astype(str).str.lower().str.strip()
    interactions = interactions[interactions["norm_title"].isin(common_titles)]

    all_user_groups = {
        uid: grp["item_name"].tolist()
        for uid, grp in interactions.groupby("user_id")
    }

    def compute_metrics(rec_titles, test_set):
        hit_vec = [1 if t in test_set else 0 for t in rec_titles[:top_k]]
        num_hits = sum(hit_vec)
        dcg = sum(rel / np.log2(i + 2) for i, rel in enumerate(hit_vec))
        idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(test_set), top_k)))
        return {
            "HitRate": 1.0 if num_hits > 0 else 0.0,
            "Precision": num_hits / top_k,
            "Recall": num_hits / len(test_set),
            "NDCG": dcg / idcg if idcg > 0 else 0.0,
        }

    model_order = [
        "Balanced Hybrid (New)",
        "Inverse Hybrid (Prev)",
        "Implicit MF",
        "CosineSimilarity",
        "GNN",
        "KNN",
    ]

    all_summaries = []

    # 4. Run 80/20 benchmark for each min_user_games in [10, 20, 30, 40, 50]
    for min_games in min_games_grid:
        rng = np.random.default_rng(seed)
        eligible_users = [uid for uid, games in all_user_groups.items() if len(games) >= min_games]

        if max_users and len(eligible_users) > max_users:
            eligible_users = list(rng.choice(eligible_users, size=max_users, replace=False))

        print(f"\nEvaluating min_user_games = {min_games} on {len(eligible_users)} users (RRF_K={rrf_k})...")

        metrics = {m: [] for m in model_order}
        hyb_j_prev, hyb_j_new = [], []

        for uid in eligible_users:
            games = np.array(all_user_groups[uid])
            shuffled = rng.permutation(games)

            split_idx = max(1, int(len(shuffled) * 0.8))
            train_games = shuffled[:split_idx].tolist()
            test_games = {g.lower().strip() for g in shuffled[split_idx:]}

            if not test_games:
                continue

            model_results = get_four_model_candidates(
                train_games,
                imf_model,
                app_index_map,
                app_id_to_index_map,
                game_title,
                title_to_app_id_map,
                gnn_ctx,
                candidates_per_model=candidates_per_model,
            )

            if not any(model_results.values()):
                continue

            fused = fuse_both_jaccard_modes(
                model_results,
                excluded=train_games,
                candidate_limit=candidates_per_model,
                top_k=top_k,
                rrf_k=rrf_k,
                alpha=alpha,
            )

            hyb_j_prev.append(fused["prev_top_j_mat"].loc["Hybrid", "M_i"])
            hyb_j_new.append(fused["new_top_j_mat"].loc["Hybrid", "M_i"])

            metrics["Balanced Hybrid (New)"].append(compute_metrics(fused["new_titles"], test_games))
            metrics["Inverse Hybrid (Prev)"].append(compute_metrics(fused["prev_titles"], test_games))
            metrics["Implicit MF"].append(
                compute_metrics([r["title"].lower().strip() for r in model_results["Implicit Matrix Factorization"][:top_k]], test_games)
            )
            metrics["CosineSimilarity"].append(
                compute_metrics([r["title"].lower().strip() for r in model_results["CosineSimilarity"][:top_k]], test_games)
            )
            metrics["GNN"].append(
                compute_metrics([r["title"].lower().strip() for r in model_results["GNN"][:top_k]], test_games)
            )
            metrics["KNN"].append(
                compute_metrics([r["title"].lower().strip() for r in model_results["KNN"][:top_k]], test_games)
            )

        rows = []
        for m in model_order:
            m_list = metrics[m]
            j_val = None
            if m == "Balanced Hybrid (New)":
                j_val = round(float(np.mean(hyb_j_new)), 4)
            elif m == "Inverse Hybrid (Prev)":
                j_val = round(float(np.mean(hyb_j_prev)), 4)

            row = {
                "Min Games": min_games,
                "Model": m,
                "Users": len(m_list),
                f"HitRate@{top_k}": round(float(np.mean([x["HitRate"] for x in m_list])), 4),
                f"Precision@{top_k}": round(float(np.mean([x["Precision"] for x in m_list])), 4),
                f"Recall@{top_k}": round(float(np.mean([x["Recall"] for x in m_list])), 4),
                f"NDCG@{top_k}": round(float(np.mean([x["NDCG"] for x in m_list])), 4),
                f"Mean Top-{top_k} Jaccard (M_i)": j_val,
            }
            rows.append(row)
            all_summaries.append(row)

        print("=" * 96)
        print(f"80/20 BENCHMARK — MIN_USER_GAMES = {min_games} (RRF_K={rrf_k}, alpha={alpha})")
        print("=" * 96)
        print(pd.DataFrame(rows).drop(columns=["Min Games"]).to_string(index=False))

    return pd.DataFrame(all_summaries)


if __name__ == "__main__":
    evaluate_min_games_sweep(
        australian_csv_path=r"australian_users_items_filtered.csv",
        model_pkl_path=r"implicit_mf_model.pkl",
        min_games_grid=[10, 20, 30, 40, 50],
        candidates_per_model=100,
        top_k=10,
        rrf_k=10,
        alpha=0.20,
        max_users=1000,
        only_played=True,
    )

# Evaluating min_user_games = 10 on 1000 users (RRF_K=10)...
# ================================================================================================
# 80/20 BENCHMARK — MIN_USER_GAMES = 10 (RRF_K=10, alpha=0.2)
# ================================================================================================
#                 Model  Users  HitRate@10  Precision@10  Recall@10  NDCG@10  Mean Top-10 Jaccard (M_i)
# Balanced Hybrid (New)   1000       0.580        0.0827     0.1365   0.1327                     0.2635
# Inverse Hybrid (Prev)   1000       0.589        0.0887     0.1467   0.1439                     0.2428
#           Implicit MF   1000       0.626        0.0997     0.1544   0.1491                        NaN
#      CosineSimilarity   1000       0.561        0.0775     0.1317   0.1406                        NaN
#                   GNN   1000       0.338        0.0439     0.0702   0.0655                        NaN
#                   KNN   1000       0.281        0.0324     0.0572   0.0503                        NaN

# Evaluating min_user_games = 20 on 1000 users (RRF_K=10)...
# ================================================================================================
# 80/20 BENCHMARK — MIN_USER_GAMES = 20 (RRF_K=10, alpha=0.2)
# ================================================================================================
#                 Model  Users  HitRate@10  Precision@10  Recall@10  NDCG@10  Mean Top-10 Jaccard (M_i)
# Balanced Hybrid (New)   1000       0.650        0.0961     0.1214   0.1369                     0.2546
# Inverse Hybrid (Prev)   1000       0.667        0.1016     0.1281   0.1450                     0.2366
#           Implicit MF   1000       0.740        0.1273     0.1562   0.1693                        NaN
#      CosineSimilarity   1000       0.621        0.0926     0.1174   0.1388                        NaN
#                   GNN   1000       0.386        0.0492     0.0618   0.0638                        NaN
#                   KNN   1000       0.284        0.0329     0.0426   0.0450                        NaN

# Evaluating min_user_games = 30 on 1000 users (RRF_K=10)...
# ================================================================================================
# 80/20 BENCHMARK — MIN_USER_GAMES = 30 (RRF_K=10, alpha=0.2)
# ================================================================================================
#                 Model  Users  HitRate@10  Precision@10  Recall@10  NDCG@10  Mean Top-10 Jaccard (M_i)
# Balanced Hybrid (New)   1000       0.696        0.1140     0.1152   0.1422                     0.2500
# Inverse Hybrid (Prev)   1000       0.740        0.1249     0.1269   0.1542                     0.2342
#           Implicit MF   1000       0.821        0.1573     0.1581   0.1975                        NaN
#      CosineSimilarity   1000       0.680        0.1055     0.1081   0.1357                        NaN
#                   GNN   1000       0.454        0.0616     0.0612   0.0729                        NaN
#                   KNN   1000       0.338        0.0394     0.0394   0.0474                        NaN

# Evaluating min_user_games = 40 on 1000 users (RRF_K=10)...
# ================================================================================================
# 80/20 BENCHMARK — MIN_USER_GAMES = 40 (RRF_K=10, alpha=0.2)
# ================================================================================================
#                 Model  Users  HitRate@10  Precision@10  Recall@10  NDCG@10  Mean Top-10 Jaccard (M_i)
# Balanced Hybrid (New)   1000       0.766        0.1275     0.1077   0.1490                     0.2463
# Inverse Hybrid (Prev)   1000       0.788        0.1342     0.1137   0.1583                     0.2304
#           Implicit MF   1000       0.890        0.1815     0.1527   0.2107                        NaN
#      CosineSimilarity   1000       0.733        0.1178     0.1009   0.1423                        NaN
#                   GNN   1000       0.518        0.0751     0.0642   0.0793                        NaN
#                   KNN   1000       0.371        0.0443     0.0376   0.0535                        NaN

# Evaluating min_user_games = 50 on 1000 users (RRF_K=10)...
# ================================================================================================
# 80/20 BENCHMARK — MIN_USER_GAMES = 50 (RRF_K=10, alpha=0.2)
# ================================================================================================
#                 Model  Users  HitRate@10  Precision@10  Recall@10  NDCG@10  Mean Top-10 Jaccard (M_i)
# Balanced Hybrid (New)   1000       0.796        0.1420     0.1047   0.1638                     0.2393
# Inverse Hybrid (Prev)   1000       0.816        0.1495     0.1104   0.1732                     0.2249
#           Implicit MF   1000       0.890        0.2019     0.1480   0.2309                        NaN
#      CosineSimilarity   1000       0.757        0.1267     0.0939   0.1505                        NaN
#                   GNN   1000       0.512        0.0723     0.0529   0.0770                        NaN
#                   KNN   1000       0.383        0.0476     0.0350   0.0559                        NaN