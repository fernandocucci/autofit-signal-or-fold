"""Figure: gain of each Autofit column set, on the fold Autofit sees and on 100,000 held-out rows.
Usage: python src/transfer_plot.py   (reads transfer/transfer_gains.csv, writes transfer_gains.png)
"""
import os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
g = pd.read_csv(f"{HERE}/transfer/attrition/transfer_gains.csv")
NAMES = {  # in the order Autofit made them
    "edfc58_004_career_ratios": "Career ratios", "edfc58_005_peer_pay": "+ pay against peers",
    "edfc58_006_strain_scores": "+ strain scores", "edfc58_007_value_counts": "+ value counts",
    "edfc58_008_reward_gap": "+ reward gap", "676493_004_user_logreg_score": "Logistic-regression score",
    "676493_005_user_pairwise_products": "Pairwise products", "676493_006_original_value_rates": "Leave rates from original data",
    "676493_007_ordered_education_workmode": "Ordered category codes",
}
INK, MUTED = "#191919", "#666666"
SERIES = {"tabpfn4": ("TabPFN-4", "#257de0", "o"), "xgbes": ("XGBoost", "#00b894", "^")}
fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharex=True, sharey=True)
panels = [("One fold of 6,250 rows (what Autofit sees)", "fold", ["tabpfn4 (Autofit)"]),
          ("100,000 held-out rows", "holdout", ["tabpfn4", "xgbes"])]
for ax, (title, rows, models) in zip(axes, panels):
    for k, m in enumerate(models):
        label, color, marker = SERIES[m.split(" ")[0]]
        d = g[(g.model == m) & (g.rows == rows)].set_index("experiment")
        for i, exp in enumerate(NAMES):
            if exp not in d.index:
                continue
            r = d.loc[exp]; yy = i + (k - (len(models) - 1) / 2) * 0.24
            ax.plot([r.lo * 1e3, r.hi * 1e3], [yy, yy], color=color, lw=2, solid_capstyle="round")
            ax.plot(r.gain * 1e3, yy, marker, color=color, ms=7, mec="white", mew=1.2,
                    label=label if i == (0 if m != "tabpfn4" else 0) else None)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=10)
    ax.grid(axis="x", color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc"); ax.tick_params(colors=MUTED, length=0)
axes[0].set_yticks(range(len(NAMES))); axes[0].set_yticklabels(NAMES.values(), color=INK, fontsize=10)
axes[0].invert_yaxis()
h, l = axes[1].get_legend_handles_labels(); u = dict(zip(l, h))
fig.legend(u.values(), u.keys(), frameon=False, fontsize=9.5, loc="upper left", bbox_to_anchor=(0.005, 0.9), ncols=3, labelcolor=INK)
fig.supxlabel("Change in ROC AUC against no added columns, in thousandths (0.5 = 0.0005)", color=MUTED, fontsize=9.5, x=0.6)
fig.suptitle("Columns that Autofit added: no gain on any of three models", x=0.01, y=0.985, ha="left", fontsize=14, color=INK, weight="bold")
fig.text(0.01, 0.915, "Point: change in ROC AUC. Line: 95% interval from 300 paired bootstrap samples of the scored rows. "
         "Each model learns from the same 43,750 rows. On the held-out rows, TabPFN-4 has the two sets that Autofit ranked highest.", fontsize=9, color=MUTED)
fig.tight_layout(rect=(0, 0, 1, 0.86))
fig.savefig(f"{HERE}/transfer_gains.png", dpi=170, facecolor="white")
