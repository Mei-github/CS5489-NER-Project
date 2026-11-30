import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("results/summary.csv")
df["shots"] = df["shot"].astype(int)
df = df.sort_values("shots")

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(df["shots"], df["F1"], marker="o", linewidth=2, label="Qwen/DeepSeek (ours)")
ax.axhline(0.8608, linestyle="--", color="gray", label="BiLSTM-CRF (A)")
for x, y in zip(df["shots"], df["F1"]):
    ax.annotate("%.3f" % y, (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
ax.set_xlabel("Number of few-shot examples")
ax.set_ylabel("Entity-level F1")
ax.set_xticks(df["shots"])
ax.set_ylim(0.84, 0.90)
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("results/fig_f1_vs_shots.png", dpi=300)

fig2, ax2 = plt.subplots(figsize=(7, 4))
types = ["PER", "LOC", "ORG", "MISC"]
width = 0.2
for i, t in enumerate(types):
    ax2.bar(df["shots"] + (i - 1.5) * width, df["F1_" + t], width, label=t)
ax2.set_xlabel("Number of few-shot examples")
ax2.set_ylabel("F1 by entity type")
ax2.set_xticks(df["shots"])
ax2.set_ylim(0.6, 1.0)
ax2.legend(ncol=4)
ax2.grid(axis="y", alpha=0.3)
fig2.tight_layout()
fig2.savefig("results/fig_f1_by_type.png", dpi=300)
print("saved results/fig_f1_vs_shots.png, results/fig_f1_by_type.png")
