"""Draw Figure 2 (confusion matrix) and Figure 3 (genetic algorithm convergence) from the CSV files in results/."""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.labelsize": 9.5, "legend.fontsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight"})

def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))

# Figure 2: test split, seed 0
cm = [[int(r["predicted_real"]), int(r["predicted_fake"])] for r in rows("results/confusion_matrix.csv")]
pc = [[100 * v / sum(r) for v in r] for r in cm]
fig, ax = plt.subplots(figsize=(3.6, 2.9), layout="constrained")
im = ax.imshow(pc, cmap="Blues", vmin=0, vmax=100)
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{cm[i][j]:,}\n({pc[i][j]:.1f}%)", ha="center", va="center", color="white" if pc[i][j] > 50 else "black")
ax.set_xticks([0, 1], ["Real", "Fake"]); ax.set_yticks([0, 1], ["Real", "Fake"])
ax.set_xlabel("Predicted label"); ax.set_ylabel("True label")
ax.set_xticks([0.5], minor=True); ax.set_yticks([0.5], minor=True)
ax.grid(which="minor", color="white", lw=2); ax.tick_params(which="both", length=0)
for s in ax.spines.values():
    s.set_visible(False)
cb = fig.colorbar(im, ax=ax, shrink=0.9, ticks=[0, 25, 50, 75, 100])
cb.set_label("Share of true class (%)"); cb.outline.set_visible(False)
fig.savefig("Fig2.png"); plt.close(fig)

# Figure 3: best validation macro-F1 in each generation
h = rows("results/convergence.csv")
fig, ax = plt.subplots(figsize=(4.7, 3.0), layout="constrained")
for s, (c, m, l, ms, fc) in enumerate([("#0072B2", "o", "-", 7, "none"), ("#D55E00", "s", "--", 4.2, "#D55E00"), ("#333333", "^", ":", 4.6, "#333333")]):
    ax.plot([int(r["generation"]) for r in h], [float(r[f"seed_{s}"]) for r in h], color=c, marker=m, ls=l, lw=1.4, ms=ms, mfc=fc, mec=c, mew=1.1, label=f"Seed {s}", zorder=3 + s)
ax.set_xlabel("Generation (0 = initial population)"); ax.set_ylabel("Best validation macro-F1")
ax.set_xticks(range(0, 16, 3)); ax.set_yticks([0.963, 0.964, 0.965, 0.966, 0.967])
ax.set_xlim(-0.5, 15.5); ax.set_ylim(0.963, 0.967); ax.yaxis.set_major_formatter("{x:.3f}")
ax.grid(axis="y", color="#E3E3E3", lw=0.6); ax.set_axisbelow(True); ax.legend(loc="lower right", handlelength=3)
fig.savefig("Fig3.png"); plt.close(fig)
