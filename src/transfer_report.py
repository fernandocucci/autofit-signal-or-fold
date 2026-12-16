"""Gain of each Autofit column set over the baseline, per model, with a paired bootstrap interval.
Usage: python src/transfer_report.py <case>   (reads transfer/preds and the Autofit sessions' own fold predictions)
"""
import glob, json, os, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

CASE = sys.argv[1]
HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "transfer", CASE)
FIRST = {"attrition": "edfc58", "flights": "806daf"}[CASE]
SESS = os.path.expanduser("~/.autofit/sessions")
y = {k: pd.read_parquet(f"{HERE}/frames/y_{k}.parquet")["y"].to_numpy() for k in ["val", "hold"]}
rng = np.random.default_rng(0)
BOOT = {k: [rng.integers(0, len(v), len(v)) for _ in range(300)] for k, v in y.items()}


def gain(part, p, base):
    """AUC(p) - AUC(base) on the same rows, and the 95% interval when the rows are resampled."""
    d = [roc_auc_score(y[part][i], p[i]) - roc_auc_score(y[part][i], base[i]) for i in BOOT[part]]
    return roc_auc_score(y[part], p) - roc_auc_score(y[part], base), np.percentile(d, 2.5), np.percentile(d, 97.5)


def tabpfn(name):  # what Autofit itself scored: TabPFN-4 on the fold
    s, n = name.split("_", 1) if name != "baseline" else (FIRST, "001_baseline")
    d = glob.glob(f"{SESS}/{s}/work/experiments_*/{n}")[0]
    val_idx = np.load(glob.glob(f"{SESS}/{FIRST}/work/experiments_*/001_baseline/oof_indices.npy")[0])
    idx, pr = np.load(f"{d}/oof_indices.npy"), np.load(f"{d}/oof_probas.npy")
    assert (np.sort(idx) == np.sort(val_idx)).all()
    assert (idx == val_idx).all()  # already in ascending row order, as y_val
    return pr.reshape(-1, 2)[:, 1]


models = sorted({os.path.basename(p).split("__")[0] for p in glob.glob(f"{HERE}/preds/*__baseline__val.npy")})
names = sorted({os.path.basename(p).split("__")[1] for p in glob.glob(f"{HERE}/preds/*__val.npy")} - {"baseline"})
print("rows scored: fold", len(y["val"]), "holdout", len(y["hold"]))
rows = []
for n in names:
    if n.split("_")[0] in ("edfc58", "676493", "806daf"):
        g = gain("val", tabpfn(n), tabpfn("baseline"))
        rows.append(dict(experiment=n, model="tabpfn4 (Autofit)", rows="fold", gain=g[0], lo=g[1], hi=g[2]))
    for m in models:
        for part, label in [("val", "fold"), ("hold", "holdout")]:
            f = f"{HERE}/preds/{m}__{n}__{part}.npy"
            if os.path.exists(f):
                g = gain(part, np.load(f), np.load(f"{HERE}/preds/{m}__baseline__{part}.npy"))
                rows.append(dict(experiment=n, model=m, rows=label, gain=g[0], lo=g[1], hi=g[2]))
out = pd.DataFrame(rows)
out.to_csv(f"{HERE}/transfer_gains.csv", index=False)
# absolute AUC of every model and column set
auc = [dict(experiment=n, model=m, **{k: roc_auc_score(y[k], np.load(f"{HERE}/preds/{m}__{n}__{k}.npy")) for k in ["val", "hold"]})
       for n in ["baseline"] + names for m in models if os.path.exists(f"{HERE}/preds/{m}__{n}__hold.npy")]
pd.DataFrame(auc).round(5).to_csv(f"{HERE}/transfer_auc.csv", index=False)
print("baseline AUC  tabpfn4 fold:", round(roc_auc_score(y["val"], tabpfn("baseline")), 5),
      {m: [round(roc_auc_score(y[k], np.load(f"{HERE}/preds/{m}__baseline__{k}.npy")), 5) for k in ["val", "hold"]] for m in models})
pd.set_option("display.width", 200)
print(out.assign(**{c: out[c].map(lambda v: f"{v:+.5f}") for c in ["gain", "lo", "hi"]}).to_string(index=False))
