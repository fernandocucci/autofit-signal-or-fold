"""Figure: what the gate measured for each column set, and what it answered.
Usage: python src/gate_plot.py   (reads transfer/gate/*.csv, writes gate_decisions.png)
"""
import os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
INK, MUTED = "#191919", "#666666"
COLOR = {"approve": "#00b894", "skip": "#f47230"}
load = lambda *names: pd.concat([pd.read_csv(f"{HERE}/transfer/gate/{n}.csv") for n in names]).dropna(subset=["gain"])
panels = [("Employee attrition, two sessions: 9 column sets, 0 approved", load("edfc58", "676493"), "linear"),
          ("Flight delays, live session: 11 column sets, 5 approved", load("94f9be_replay"), "symlog")]
fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
for ax, (title, g, scale) in zip(axes, panels):
    g = g.reset_index(drop=True)
    for i, r in g.iterrows():
        c = COLOR[r.decision]
        ax.plot([r.lo * 1e3, r.hi * 1e3], [i, i], color=c, lw=2.5, solid_capstyle="round")
        ax.plot(r.gain * 1e3, i, "o", color=c, ms=7.5, mec="white", mew=1.2, label=r.decision)
    ax.axvline(0, color=MUTED, lw=1)
    if scale == "symlog":
        ax.set_xscale("symlog", linthresh=10); ax.set_xticks([-5, 0, 5, 10, 20, 50, 150]); ax.set_xticklabels(["-5", "0", "5", "10", "20", "50", "150"])
    ax.set_yticks(range(len(g))); ax.set_yticklabels([n.split("_", 1)[1].replace("_", " ") for n in g.experiment], color=INK, fontsize=9.5)
    ax.invert_yaxis()
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=10)
    ax.grid(axis="x", color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc"); ax.tick_params(colors=MUTED, length=0)
h, l = axes[1].get_legend_handles_labels(); u = dict(zip(l, h))
fig.legend([u["approve"], u["skip"]], ["Approve: the interval is above zero", "Skip: no TabPFN run"], frameon=False, fontsize=9.5,
           loc="upper left", bbox_to_anchor=(0.005, 0.9), ncols=2, labelcolor=INK)
fig.supxlabel("Change in ROC AUC with XGBoost against the experiment it builds on, in thousandths (5 = 0.005)", color=MUTED, fontsize=9.5)
fig.suptitle("The gate: a local XGBoost test of each Autofit experiment before it takes TabPFN tokens", x=0.01, y=0.985, ha="left",
             fontsize=14, color=INK, weight="bold")
fig.text(0.01, 0.915, "Point: change in ROC AUC on training rows that the Autofit fold does not score. Line: 95% interval from 300 paired bootstrap samples.",
         fontsize=9, color=MUTED)
fig.tight_layout(rect=(0, 0, 1, 0.86))
fig.savefig(f"{HERE}/gate_decisions.png", dpi=170, facecolor="white")
