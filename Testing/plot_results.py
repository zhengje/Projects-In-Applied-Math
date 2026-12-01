import matplotlib.pyplot as plt
import numpy as np

# 1. Exact data from your RRF_K sweep benchmark
k_vals = [5, 10, 20, 30, 60]

new_ndcg = [0.1357, 0.1327, 0.1336, 0.1346, 0.1314]
prev_ndcg = [0.1419, 0.1439, 0.1440, 0.1414, 0.1323]

new_hr = [0.605, 0.580, 0.562, 0.568, 0.568]
prev_hr = [0.596, 0.589, 0.600, 0.587, 0.579]

new_jaccard = [0.2640, 0.2635, 0.2453, 0.2240, 0.1730]
prev_jaccard = [0.2391, 0.2428, 0.2251, 0.2002, 0.1615]

# =========================================================================
# PLOT 1: RRF_K SENSITIVITY (NDCG@10 vs. TOP-10 JACCARD CONSENSUS)
# =========================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=300)

# Left panel: Predictive Accuracy (NDCG@10)
ax1.plot(k_vals, prev_ndcg, marker="o", linewidth=2.2, color="#1f77b4", label="Inverse Hybrid (Prev)")
ax1.plot(k_vals, new_ndcg, marker="s", linewidth=2.2, color="#ff7f0e", label="Balanced Hybrid (New, α=0.2)")
ax1.axhline(0.1491, linestyle="--", color="#2ca02c", alpha=0.8, label="Implicit MF Base (0.1491)")
ax1.axhline(0.1406, linestyle=":", color="#7f7f7f", alpha=0.8, label="Cosine Similarity Base (0.1406)")
ax1.set_title("A. Ranking Accuracy (NDCG@10) vs. RRF_K", fontsize=12, fontweight="bold")
ax1.set_xlabel("RRF Constant (rrf_k)", fontsize=11)
ax1.set_ylabel("NDCG@10 (1,000 Users)", fontsize=11)
ax1.set_xticks(k_vals)
ax1.set_ylim(0.125, 0.155)
ax1.grid(True, linestyle="--", alpha=0.35)
ax1.legend(loc="lower left", fontsize=9)

# Right panel: Ensemble Consensus (Mean Top-10 Jaccard M_i)
ax2.plot(k_vals, new_jaccard, marker="s", linewidth=2.2, color="#ff7f0e", label="Balanced Hybrid (New, α=0.2)")
ax2.plot(k_vals, prev_jaccard, marker="o", linewidth=2.2, color="#1f77b4", label="Inverse Hybrid (Prev)")
ax2.set_title("B. Ensemble Consensus (Top-10 Jaccard M_i) vs. RRF_K", fontsize=12, fontweight="bold")
ax2.set_xlabel("RRF Constant (rrf_k)", fontsize=11)
ax2.set_ylabel("Mean Top-10 Jaccard with Base Models (M_i)", fontsize=11)
ax2.set_xticks(k_vals)
ax2.set_ylim(0.15, 0.28)
ax2.grid(True, linestyle="--", alpha=0.35)
ax2.legend(loc="upper right", fontsize=9)

plt.tight_layout()
plt.savefig("plot1_rrf_k_sensitivity.png")



# =========================================================================
# PLOT 2: 4x4 CANDIDATE JACCARD HEATMAP + WEIGHT SHIFT
# =========================================================================
labels = ["KNN", "CosineSim", "Implicit MF", "GNN"]
matrix = np.array([
    [1.0000, 0.5873, 0.1299, 0.1696],
    [0.5873, 1.0000, 0.1696, 0.0929],
    [0.1299, 0.1696, 1.0000, 0.0638],
    [0.1696, 0.0929, 0.0638, 1.0000],
])
w_prev = [0.2072, 0.2113, 0.2867, 0.2947]
w_new = [0.2731, 0.2700, 0.2300, 0.2269]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=300)

im = ax1.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
ax1.set_xticks(range(4))
ax1.set_yticks(range(4))
ax1.set_xticklabels(labels, fontsize=10)
ax1.set_yticklabels(labels, fontsize=10)
ax1.set_title("A. Candidate Pool Jaccard Overlap (Top 100)", fontsize=11, fontweight="bold")
for i in range(4):
    for j in range(4):
        color = "white" if matrix[i, j] > 0.5 else "black"
        ax1.text(j, i, f"{matrix[i, j]:.4f}", ha="center", va="center", color=color, fontsize=10)
fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

y = np.arange(len(labels))
h = 0.35
ax2.barh(y - h/2, w_prev, height=h, label="Inverse Weighting (Prev)", color="#1f77b4")
ax2.barh(y + h/2, w_new, height=h, label="Balanced Consensus (New, α=0.2)", color="#ff7f0e")
ax2.axvline(0.25, linestyle="--", color="gray", alpha=0.7, label="Equal Weight (0.25)")
ax2.set_yticks(y)
ax2.set_yticklabels(labels, fontsize=10)
ax2.invert_yaxis()
ax2.set_xlim(0, 0.35)
ax2.set_xlabel("Assigned Fusion Weight", fontsize=11)
ax2.set_title("B. Model Fusion Weights by Scheme", fontsize=11, fontweight="bold")
ax2.grid(axis="x", linestyle="--", alpha=0.35)
ax2.legend(loc="lower right", fontsize=9)

plt.tight_layout()
plt.savefig("plot2_jaccard_and_weights.png")
