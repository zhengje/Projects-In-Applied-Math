import pickle
import numpy as np
import matplotlib.pyplot as plt

with open("gnn_mappings.pkl", "rb") as f:
    mappings = pickle.load(f)

loss_history = mappings.get("loss_history", [])
if not loss_history:
    raise ValueError("No loss_history found in gnn_mappings.pkl.")

epochs = np.arange(1, len(loss_history) + 1)
best_epoch = int(np.argmin(loss_history)) + 1
best_loss = float(np.min(loss_history))

fig, ax = plt.subplots(figsize=(9, 5), dpi=300)

ax.plot(epochs, loss_history, color="#1f77b4", linewidth=2.2, label="Avg BPR Loss (Train)")
ax.axhline(np.log(2), color="#7f7f7f", linestyle="--", linewidth=1.2, alpha=0.8,
           label=f"Random Guess Baseline ln(2) = {np.log(2):.4f}")
ax.scatter([best_epoch], [best_loss], color="#d62728", zorder=5, s=60,
           label=f"Best Checkpoint (Epoch {best_epoch}: {best_loss:.4f})")

ax.set_title("LightGCN Training Cost Function (BPR Loss vs. Epochs)", fontsize=12, fontweight="bold")
ax.set_xlabel("Epoch", fontsize=10.5)
ax.set_ylabel("Average Bayesian Personalized Ranking (BPR) Loss", fontsize=10.5)
ax.grid(True, linestyle="--", alpha=0.35)
ax.legend(loc="upper right", fontsize=9.5)

plt.tight_layout()
plt.savefig("gnn_cost_function.png")
plt.show()
print(f"Saved gnn_cost_function.png | Epochs: {len(loss_history)} | Best Loss: {best_loss:.4f} at Epoch {best_epoch}")