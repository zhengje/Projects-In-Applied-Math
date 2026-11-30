import os
import pickle
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import FinalGNNMethod as gnn_script

# MAPPINGS_FILE = gnn_script.MAPPINGS_FILE


# def plot_loss_history():
#     if not os.path.exists(MAPPINGS_FILE):
#         gnn_script.train_and_save_artifacts()

#     with open(MAPPINGS_FILE, "rb") as f:
#         data = pickle.load(f)

#     cost = data["loss_history"] if isinstance(data, dict) else data
#     epochs = range(1, len(cost) + 1)

#     plt.figure(figsize=(8, 5))
#     plt.plot(epochs, cost, label="Training Cost (BPR Loss)", linewidth=2)

#     if isinstance(data, dict) and "val_loss" in data:
#         plt.plot(range(1, len(data["val_loss"]) + 1), data["val_loss"], label="Validation Cost", linewidth=2)

#     plt.title("LightGCN Cost Function over Epochs")
#     plt.xlabel("Epoch")
#     plt.ylabel("Cost (BPR Loss)")
#     plt.grid(True, linestyle="--", alpha=0.6)
#     plt.legend()
#     plt.tight_layout()
#     plt.show()


# if __name__ == "__main__":
#     plot_loss_history()



#For minimum 5 games and RRF_k = 60
# 1. 80/20 Benchmark Results (1,000 Users, Top-10)
# benchmark_df = pd.DataFrame({
#     "Model": ["Jaccard Hybrid RRF", "KNN", "CosineSimilarity", "Implicit MF", "GNN (LightGCN)"],
#     "HitRate@10": [0.4980, 0.2380, 0.5180, 0.5670, 0.3070],
#     "Precision@10": [0.0658, 0.0261, 0.0700, 0.0854, 0.0368],
#     "Recall@10": [0.1430, 0.0614, 0.1483, 0.1584, 0.0712],
#     "NDCG@10": [0.1247, 0.0507, 0.1426, 0.1465, 0.0588],
# })

# # 2. 4x4 Jaccard Overlap Matrix
# overlap_labels = ["KNN", "CosineSim", "Implicit MF", "GNN"]
# overlap_matrix = np.array([
#     [1.0000, 0.5873, 0.1299, 0.1696],
#     [0.5873, 1.0000, 0.1696, 0.0929],
#     [0.1299, 0.1696, 1.0000, 0.0638],
#     [0.1696, 0.0929, 0.0638, 1.0000],
# ])

# # 3. Average Jaccard Independence Weights Across 1,000 Users
# weight_labels = ["KNN", "CosineSim", "Implicit MF", "GNN"]
# avg_weights = [0.2220, 0.2186, 0.2634, 0.2959]


# # =============================================================================
# # PLOT 1: 80/20 Evaluation Benchmark Metrics
# # =============================================================================
# fig1, ax1 = plt.subplots(figsize=(11, 5.5))
# metrics = ["HitRate@10", "Recall@10", "NDCG@10", "Precision@10"]
# x = np.arange(len(benchmark_df["Model"]))
# width = 0.19
# colors = ["#2b5c8f", "#388e3c", "#f57c00", "#8e24aa"]

# for i, (metric, color) in enumerate(zip(metrics, colors)):
#     offset = (i - 1.5) * width
#     bars = ax1.bar(x + offset, benchmark_df[metric], width, label=metric, color=color, edgecolor="white")
#     for bar in bars:
#         h = bar.get_height()
#         ax1.annotate(
#             f"{h:.3f}",
#             xy=(bar.get_x() + bar.get_width() / 2, h),
#             xytext=(0, 3),
#             textcoords="offset points",
#             ha="center",
#             va="bottom",
#             fontsize=8.5,
#             fontweight="bold" if metric == "HitRate@10" else "normal",
#         )

# ax1.set_title("80/20 Evaluation Benchmark: Jaccard Hybrid RRF vs. Individual Models (1,000 Users, Top-10)", fontsize=12, fontweight="bold", pad=12)
# ax1.set_xticks(x)
# ax1.set_xticklabels(benchmark_df["Model"], fontsize=10, fontweight="bold")
# ax1.set_ylabel("Score", fontsize=10)
# ax1.set_ylim(0, 0.65)
# ax1.grid(axis="y", linestyle="--", alpha=0.5)
# ax1.legend(frameon=True, ncol=4, loc="upper right")
# fig1.tight_layout()
# fig1.savefig("plot1_benchmark_metrics.png", dpi=300, bbox_inches="tight")


# # =============================================================================
# # PLOT 2: 4x4 Model Jaccard Overlap Heatmap
# # =============================================================================
# fig2, ax2 = plt.subplots(figsize=(7, 6))
# im = ax2.imshow(overlap_matrix, cmap="Blues", vmin=0, vmax=1)
# ax2.set_xticks(np.arange(len(overlap_labels)))
# ax2.set_yticks(np.arange(len(overlap_labels)))
# ax2.set_xticklabels(overlap_labels, fontsize=10, fontweight="bold", rotation=15, ha="right")
# ax2.set_yticklabels(overlap_labels, fontsize=10, fontweight="bold")
# ax2.set_title("4×4 Model Jaccard Overlap Matrix", fontsize=12, fontweight="bold", pad=12)

# for i in range(len(overlap_labels)):
#     for j in range(len(overlap_labels)):
#         val = overlap_matrix[i, j]
#         ax2.text(
#             j, i, f"{val:.4f}",
#             ha="center", va="center",
#             color="white" if val > 0.5 else "black",
#             fontsize=10, fontweight="bold"
#         )

# fig2.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
# fig2.tight_layout()
# fig2.savefig("plot2_jaccard_overlap.png", dpi=300, bbox_inches="tight")


# # =============================================================================
# # PLOT 3: Average Jaccard Independence Weights
# # =============================================================================
# fig3, ax3 = plt.subplots(figsize=(7.5, 5))
# bar_colors = ["#5c6bc0", "#26a69a", "#ffa726", "#ef5350"]
# w_bars = ax3.bar(weight_labels, avg_weights, color=bar_colors, width=0.5, edgecolor="white")

# for bar in w_bars:
#     h = bar.get_height()
#     ax3.annotate(
#         f"{h:.4f}\n({h*100:.1f}%)",
#         xy=(bar.get_x() + bar.get_width() / 2, h),
#         xytext=(0, 4),
#         textcoords="offset points",
#         ha="center", va="bottom", fontsize=9.5, fontweight="bold"
#     )

# ax3.set_title("Average Jaccard Independence Weights Across Users", fontsize=12, fontweight="bold", pad=12)
# ax3.set_ylabel("Weight Share", fontsize=10)
# ax3.set_ylim(0, 0.36)
# ax3.grid(axis="y", linestyle="--", alpha=0.5)
# fig3.tight_layout()
# fig3.savefig("plot3_jaccard_weights.png", dpi=300, bbox_inches="tight")

# print("Saved 3 separate charts: plot1_benchmark_metrics.png, plot2_jaccard_overlap.png, plot3_jaccard_weights.png")
# plt.show()


# #--------------------------------------------------------------------------------------------
# #Plots for varying minimum number of games that users have playes while keeping rrf_k = 60
# #--------------------------------------------------------------------------------------------

# #Full sweep data from your JaccardTest.py runs (1,000 users per tier, Top-10)
# tiers = ["≥ 5", "≥ 10", "≥ 15", "≥ 20", "≥ 25", "≥ 50"]
# x = np.arange(len(tiers))

# hit_rates = {
#     "Jaccard Hybrid RRF": [0.498, 0.579, 0.593, 0.637, 0.671, 0.766],
#     "Implicit MF":        [0.567, 0.626, 0.699, 0.740, 0.786, 0.890],
#     "Cosine Similarity":  [0.518, 0.561, 0.595, 0.621, 0.660, 0.757],
#     "GNN (LightGCN)":     [0.307, 0.338, 0.355, 0.386, 0.421, 0.512],
#     "KNN":                [0.238, 0.281, 0.265, 0.284, 0.318, 0.383],
# }

# hybrid_metrics = {
#     "HitRate@10":   [0.4980, 0.5790, 0.5930, 0.6370, 0.6710, 0.7660],
#     "NDCG@10":      [0.1247, 0.1323, 0.1312, 0.1281, 0.1292, 0.1476],
#     "Recall@10":    [0.1430, 0.1410, 0.1328, 0.1200, 0.1143, 0.0978],
#     "Precision@10": [0.0658, 0.0820, 0.0886, 0.0935, 0.1011, 0.1329],
# }

# weights_by_tier = {
#     "GNN (LightGCN)":    [0.2959, 0.2974, 0.2984, 0.2995, 0.3006, 0.3023],
#     "Implicit MF":       [0.2634, 0.2595, 0.2575, 0.2559, 0.2541, 0.2518],
#     "KNN":               [0.2220, 0.2231, 0.2239, 0.2241, 0.2245, 0.2247],
#     "Cosine Similarity": [0.2186, 0.2200, 0.2202, 0.2205, 0.2208, 0.2213],
# }


# # =============================================================================
# # PLOT 1: HitRate@10 Scaling Across User History Depth (All 5 Models)
# # =============================================================================
# fig1, ax1 = plt.subplots(figsize=(10, 5.5))

# styles = {
#     "Jaccard Hybrid RRF": {"color": "#1f4e78", "marker": "o", "lw": 3.0, "ms": 8, "zorder": 5},
#     "Implicit MF":        {"color": "#f57c00", "marker": "s", "lw": 2.0, "ms": 6, "zorder": 4},
#     "Cosine Similarity":  {"color": "#388e3c", "marker": "^", "lw": 2.0, "ms": 7, "zorder": 3},
#     "GNN (LightGCN)":     {"color": "#d32f2f", "marker": "D", "lw": 2.0, "ms": 6, "zorder": 3},
#     "KNN":                {"color": "#7b1fa2", "marker": "v", "lw": 1.8, "ms": 6, "zorder": 2},
# }

# for model_name, vals in hit_rates.items():
#     st = styles[model_name]
#     ax1.plot(tiers, vals, label=model_name, color=st["color"], marker=st["marker"],
#              linewidth=st["lw"], markersize=st["ms"], zorder=st["zorder"])

# # Annotate key values for Jaccard Hybrid RRF and GNN
# for i, val in enumerate(hit_rates["Jaccard Hybrid RRF"]):
#     ax1.annotate(f"{val:.3f}", (tiers[i], val), textcoords="offset points",
#                  xytext=(0, 8), ha="center", fontsize=8.5, fontweight="bold", color="#1f4e78")

# for i, val in enumerate(hit_rates["GNN (LightGCN)"]):
#     ax1.annotate(f"{val:.3f}", (tiers[i], val), textcoords="offset points",
#                  xytext=(0, -13), ha="center", fontsize=8, fontweight="bold", color="#d32f2f")

# ax1.set_title("HitRate@10 Scaling by Minimum User Game History (80/20 Split, 1,000 Users)",
#               fontsize=12, fontweight="bold", pad=12)
# ax1.set_xlabel("Minimum Games Played per User (min_user_games)", fontsize=10, fontweight="bold")
# ax1.set_ylabel("HitRate@10", fontsize=10, fontweight="bold")
# ax1.set_ylim(0.15, 0.98)
# ax1.grid(True, linestyle="--", alpha=0.5)
# ax1.legend(frameon=True, loc="upper left", ncol=2)
# fig1.tight_layout()
# fig1.savefig("HitRateVSnumGames.png", dpi=300, bbox_inches="tight")


# # =============================================================================
# # PLOT 2: Jaccard Hybrid RRF Multi-Metric Breakdown Across Tiers
# # =============================================================================
# fig2, ax2 = plt.subplots(figsize=(10.5, 5.2))
# metric_names = ["HitRate@10", "NDCG@10", "Recall@10", "Precision@10"]
# bar_colors = ["#1f4e78", "#f57c00", "#388e3c", "#8e24aa"]
# width = 0.19

# for i, (m_name, color) in enumerate(zip(metric_names, bar_colors)):
#     offset = (i - 1.5) * width
#     bars = ax2.bar(x + offset, hybrid_metrics[m_name], width, label=m_name, color=color, edgecolor="white")
#     for bar in bars:
#         h = bar.get_height()
#         ax2.annotate(f"{h:.3f}", xy=(bar.get_x() + bar.get_width() / 2, h),
#                      xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
#                      fontsize=7.5, fontweight="bold" if m_name == "HitRate@10" else "normal")

# ax2.set_title("Jaccard Hybrid RRF Performance Across User Activity Tiers (Top-10)",
#               fontsize=12, fontweight="bold", pad=12)
# ax2.set_xticks(x)
# ax2.set_xticklabels(tiers, fontsize=10, fontweight="bold")
# ax2.set_xlabel("Minimum Games Played per User (min_user_games)", fontsize=10, fontweight="bold")
# ax2.set_ylabel("Score", fontsize=10, fontweight="bold")
# ax2.set_ylim(0, 0.86)
# ax2.grid(axis="y", linestyle="--", alpha=0.5)
# ax2.legend(frameon=True, ncol=4, loc="upper left")
# fig2.tight_layout()
# fig2.savefig("JaccardPerformance.png", dpi=300, bbox_inches="tight")


# # =============================================================================
# # PLOT 3: Jaccard Independence Weight Stability Across Tiers (100% Stacked Bar)
# # =============================================================================
# fig3, ax3 = plt.subplots(figsize=(9, 5))
# stack_colors = ["#ef5350", "#ffa726", "#5c6bc0", "#26a69a"]
# bottom = np.zeros(len(tiers))

# for (model_name, w_vals), color in zip(weights_by_tier.items(), stack_colors):
#     w_arr = np.array(w_vals)
#     bars = ax3.bar(tiers, w_arr, bottom=bottom, width=0.55, label=model_name, color=color, edgecolor="white")
#     for idx, (bar, val) in enumerate(zip(bars, w_arr)):
#         ax3.text(bar.get_x() + bar.get_width() / 2, bottom[idx] + val / 2,
#                  f"{val*100:.1f}%", ha="center", va="center", color="white",
#                  fontsize=8.5, fontweight="bold")
#     bottom += w_arr

# ax3.set_title("Stability of Average Jaccard Independence Weights Across User Tiers",
#               fontsize=12, fontweight="bold", pad=12)
# ax3.set_xlabel("Minimum Games Played per User (min_user_games)", fontsize=10, fontweight="bold")
# ax3.set_ylabel("Weight Share", fontsize=10, fontweight="bold")
# ax3.set_ylim(0, 1.08)
# ax3.legend(frameon=True, ncol=4, loc="upper center")
# fig3.tight_layout()
# fig3.savefig("JaccardModelWeights.png", dpi=300, bbox_inches="tight")


# plt.show()


k_labels = ["RRF_K = 10", "RRF_K = 30", "RRF_K = 60", "RRF_K = 100"]
k_vals = [10, 30, 60, 100]
x = np.arange(len(k_labels))

# Benchmark metrics (1,000 users, min_user_games = 10, Top-10)
metrics = {
    "HitRate@10":   [0.5890, 0.5870, 0.5790, 0.5790],
    "Recall@10":    [0.1467, 0.1437, 0.1410, 0.1410],
    "NDCG@10":      [0.1439, 0.1414, 0.1323, 0.1323],
    "Precision@10": [0.0887, 0.0859, 0.0820, 0.0820],
}

# =============================================================================
# PLOT 1: Jaccard Hybrid RRF Accuracy Metrics Across RRF_K = {10, 30, 60, 100}
# =============================================================================
fig1, ax1 = plt.subplots(figsize=(9.5, 5.2))
metric_names = ["HitRate@10", "Recall@10", "NDCG@10", "Precision@10"]
colors = ["#1f4e78", "#388e3c", "#f57c00", "#8e24aa"]
width = 0.19

for i, (m_name, color) in enumerate(zip(metric_names, colors)):
    offset = (i - 1.5) * width
    bars = ax1.bar(x + offset, metrics[m_name], width, label=m_name, color=color, edgecolor="white")
    for bar in bars:
        h = bar.get_height()
        ax1.annotate(f"{h:.4f}" if h < 0.2 else f"{h:.3f}",
                     xy=(bar.get_x() + bar.get_width() / 2, h),
                     xytext=(0, 3), textcoords="offset points",
                     ha="center", va="bottom", fontsize=7.8,
                     fontweight="bold" if bar.get_x() < 0.4 else "normal")

# Reference lines for Cosine Similarity (best content baseline)
ax1.axhline(0.561, color="#1f4e78", linestyle="--", linewidth=1.1, alpha=0.65, label="CosineSim HitRate@10 (0.561)")
ax1.axhline(0.1406, color="#f57c00", linestyle=":", linewidth=1.2, alpha=0.75, label="CosineSim NDCG@10 (0.1406)")

ax1.set_title("Sensitivity of Jaccard Hybrid RRF Metrics to Smoothing Constant RRF_K (1,000 Users)",
              fontsize=11.5, fontweight="bold", pad=12)
ax1.set_xticks(x)
ax1.set_xticklabels(k_labels, fontsize=10, fontweight="bold")
ax1.set_ylabel("Score", fontsize=10, fontweight="bold")
ax1.set_ylim(0, 0.68)
ax1.grid(axis="y", linestyle="--", alpha=0.45)
ax1.legend(frameon=True, ncol=3, loc="upper right", fontsize=8.5)
fig1.tight_layout()
fig1.savefig("VaryRRFKforJaccard.png", dpi=300, bbox_inches="tight")


# =============================================================================
# PLOT 2: Top-10 Rank Trajectories Across RRF_K 
# =============================================================================
fig2, ax2 = plt.subplots(figsize=(10, 5.8))

# Rank positions across RRF_K = [10, 30, 60, 100] (11 = dropped out of Top 10)
trajectories = {
    # 4-Model Consensus Games (Solid Lines)
    "FTL: Faster Than Light (4 models)":       ([2, 1, 1, 1],     "#1f4e78", "-"),
    "Monster Train (4 models)":                ([1, 2, 2, 2],     "#2e7d32", "-"),
    "Loop Hero (4 models)":                    ([5, 3, 3, 3],     "#00838f", "-"),
    "Disco Elysium (4 models)":                ([11, 10, 4, 4],   "#6a1b9a", "-"),
    "XCOM 2 (4 models)":                       ([11, 11, 10, 5],  "#ad1457", "-"),
    "For The King (4 models)":                 ([11, 11, 11, 6],  "#c2185b", "-"),

    # 3-Model Top-Rank Games (Dashed Lines)
    "The Witcher 3 (3 models, #1 IMF)":        ([3, 4, 5, 7],     "#ef6c00", "--"),
    "Vampire Survivors (3 models, #2 IMF)":    ([4, 5, 6, 9],     "#d84315", "--"),
    "Griftlands (3 models, #3 GNN)":           ([6, 6, 7, 8],     "#795548", "--"),
    
}

for label, (ranks, color, ls) in trajectories.items():
    ax2.plot(k_labels, ranks, label=label, color=color, linestyle=ls,
             marker="o", linewidth=2.3, markersize=7)

ax2.set_yticks(range(1, 12))
ax2.set_yticklabels([f"#{r}" for r in range(1, 11)] + ["Outside\nTop 10"], fontsize=9)
ax2.invert_yaxis()  # Rank #1 at the top
ax2.axhline(10.5, color="gray", linestyle=":", linewidth=1.2)
ax2.set_title("Rank Shift as RRF_K Varies",
              fontsize=11.5, fontweight="bold", pad=12)
ax2.set_ylabel("Hybrid Rank Position", fontsize=10, fontweight="bold")
ax2.grid(True, linestyle="--", alpha=0.45)
ax2.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True, fontsize=8.5)
fig2.tight_layout()
fig2.savefig("GameRanksAcrossRRFK.png", dpi=300, bbox_inches="tight")



plt.show()