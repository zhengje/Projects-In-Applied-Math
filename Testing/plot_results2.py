import matplotlib.pyplot as plt
import numpy as np

min_games = [10, 20, 30, 40, 50]
data = {
    "Balanced Hybrid (New)": {
        "HitRate":   [0.580, 0.650, 0.696, 0.766, 0.796],
        "Precision": [0.0827, 0.0961, 0.1140, 0.1275, 0.1420],
        "Recall":    [0.1365, 0.1214, 0.1152, 0.1077, 0.1047],
        "NDCG":      [0.1327, 0.1369, 0.1422, 0.1490, 0.1638],
        "Jaccard":   [0.2635, 0.2546, 0.2500, 0.2463, 0.2393],
        "color": "#ff7f0e", "marker": "s", "ls": "-", "lw": 2.4,
    },
    "Inverse Hybrid (Prev)": {
        "HitRate":   [0.589, 0.667, 0.740, 0.788, 0.816],
        "Precision": [0.0887, 0.1016, 0.1249, 0.1342, 0.1495],
        "Recall":    [0.1467, 0.1281, 0.1269, 0.1137, 0.1104],
        "NDCG":      [0.1439, 0.1450, 0.1542, 0.1583, 0.1732],
        "Jaccard":   [0.2428, 0.2366, 0.2342, 0.2304, 0.2249],
        "color": "#1f77b4", "marker": "o", "ls": "-", "lw": 2.4,
    },
    "Implicit MF": {
        "HitRate":   [0.626, 0.740, 0.821, 0.890, 0.890],
        "Precision": [0.0997, 0.1273, 0.1573, 0.1815, 0.2019],
        "Recall":    [0.1544, 0.1562, 0.1581, 0.1527, 0.1480],
        "NDCG":      [0.1491, 0.1693, 0.1975, 0.2107, 0.2309],
        "color": "#2ca02c", "marker": "^", "ls": "--", "lw": 1.8,
    },
    "CosineSimilarity": {
        "HitRate":   [0.561, 0.621, 0.680, 0.733, 0.757],
        "Precision": [0.0775, 0.0926, 0.1055, 0.1178, 0.1267],
        "Recall":    [0.1317, 0.1174, 0.1081, 0.1009, 0.0939],
        "NDCG":      [0.1406, 0.1388, 0.1357, 0.1423, 0.1505],
        "color": "#9467bd", "marker": "d", "ls": "--", "lw": 1.8,
    },
    "GNN": {
        "HitRate":   [0.338, 0.386, 0.454, 0.518, 0.512],
        "Precision": [0.0439, 0.0492, 0.0616, 0.0751, 0.0723],
        "Recall":    [0.0702, 0.0618, 0.0612, 0.0642, 0.0529],
        "NDCG":      [0.0655, 0.0638, 0.0729, 0.0793, 0.0770],
        "color": "#d62728", "marker": "v", "ls": ":", "lw": 1.6,
    },
    "KNN": {
        "HitRate":   [0.281, 0.284, 0.338, 0.371, 0.383],
        "Precision": [0.0324, 0.0329, 0.0394, 0.0443, 0.0476],
        "Recall":    [0.0572, 0.0426, 0.0394, 0.0376, 0.0350],
        "NDCG":      [0.0503, 0.0450, 0.0474, 0.0535, 0.0559],
        "color": "#7f7f7f", "marker": "x", "ls": ":", "lw": 1.6,
    },
}

# =========================================================================
# PLOT 1: 2x2 METRIC TRAJECTORIES ACROSS MIN_USER_GAMES (10 -> 50)
# =========================================================================
fig, ax = plt.subplots(figsize=(9, 5.5), dpi=300)

for model_name, cfg in data.items():
    ax.plot(
        min_games, cfg["HitRate"],
        label=model_name, color=cfg["color"],
        marker=cfg["marker"], linestyle=cfg["ls"], linewidth=cfg["lw"]
    )

ax.set_title("HitRate@10 vs. Minimum Games Played (RRF_K=10, α=0.2)", fontsize=12, fontweight="bold")
ax.set_xlabel("Minimum Games Played per User (min_user_games)", fontsize=10.5)
ax.set_ylabel("HitRate@10", fontsize=10.5)
ax.set_xticks(min_games)
ax.grid(True, linestyle="--", alpha=0.35)
ax.legend(loc="lower right", fontsize=9, ncol=2)

plt.tight_layout()
plt.savefig("min_games_hitrate.png")


# =========================================================================
# PLOT 2: RELATIVE SCALING GAIN (% CHANGE FROM MIN=10 TO MIN=50)
# =========================================================================
model_names = list(data.keys())
hr_gain = [(data[m]["HitRate"][-1] - data[m]["HitRate"][0]) / data[m]["HitRate"][0] * 100 for m in model_names]
ndcg_gain = [(data[m]["NDCG"][-1] - data[m]["NDCG"][0]) / data[m]["NDCG"][0] * 100 for m in model_names]

x = np.arange(len(model_names))
w = 0.36

fig, ax = plt.subplots(figsize=(11, 4.8), dpi=300)
b1 = ax.bar(x - w/2, hr_gain, width=w, label="HitRate@10 % Gain (10 → 50 games)", color="#1f77b4")
b2 = ax.bar(x + w/2, ndcg_gain, width=w, label="NDCG@10 % Gain (10 → 50 games)", color="#ff7f0e")

ax.bar_label(b1, fmt="%.1f%%", padding=3, fontsize=8.5)
ax.bar_label(b2, fmt="%.1f%%", padding=3, fontsize=8.5)

ax.set_title("Data Density Scaling: Relative Performance Gain (10 vs. 50 Min Games)", fontsize=12, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels([m.replace(" (", "\n(") for m in model_names], fontsize=9.5)
ax.set_ylabel("Percentage Improvement (%)", fontsize=10)
ax.set_ylim(0, 65)
ax.grid(axis="y", linestyle="--", alpha=0.35)
ax.legend(fontsize=9.5)

plt.tight_layout()
plt.savefig("min_games_plot2_scaling_gains.png")
