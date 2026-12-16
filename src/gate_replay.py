"""What the gate would have done in finished Autofit sessions: tokens not spent, and AUC on new rows of the pick.

Reads the gate's decisions (autofit_gate.py --replay), asks the TabPFN API what each experiment's fold costs
(a quote, it takes no tokens), and compares two picks on the held-out rows of transfer/<case>/preds:
Autofit's (best fold score of all experiments) and the gated one (best fold score of the approved experiments).
Usage: autofit-python src/gate_replay.py
"""
import glob, json, os
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from tabpfn_client.api_models import EstimateCostRequest
from tabpfn_client.client import ServiceClient
from tabpfn_client.config import get_access_token
from autofit.core.models import _authorize  # Autofit's own sign-in to the TabPFN API

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CASES = {"edfc58": "attrition", "676493": "attrition", "806daf": "flights"}
BOOT = np.random.default_rng(0)


def quote(train_rows, test_rows, columns):
    _authorize()
    r = EstimateCostRequest.model_validate(dict(train_rows=train_rows, test_rows=test_rows, raw_columns=int(columns),
                                                model_version="v4", operation="predict", n_estimators=4))
    return ServiceClient.estimate_cost(r, access_token=get_access_token()).estimated_cost


def hold_auc(case, name, y, idx):
    """AUC on the held-out rows per model that has a stored prediction for this column set, with the resamples."""
    out = {}
    for f in glob.glob(f"{ROOT}/transfer/{case}/preds/*__{name}__hold.npy"):
        p = np.load(f)
        out[os.path.basename(f).split("__")[0]] = (roc_auc_score(y, p), np.array([roc_auc_score(y[i], p[i]) for i in idx]))
    return out


summary, detail = [], []
for s, case in CASES.items():
    exps = glob.glob(os.path.expanduser(f"~/.autofit/sessions/{s}/work/experiments_*"))[0]
    g = pd.read_csv(f"{ROOT}/transfer/gate/{s}.csv").fillna("")
    fold = len(np.load(f"{exps}/001_baseline/oof_indices.npy"))
    rows = sum(1 for _ in open(f"{exps}/../train.csv")) - 1
    g["fold_score"] = [json.load(open(f"{exps}/{n}/result.json"))["metrics"]["score"] for n in g.experiment]
    g["tokens"] = [quote(rows - fold, fold, c) for c in g["columns"]]
    g.insert(0, "session", s)
    detail.append(g)
    base = json.load(open(f"{exps}/001_baseline/result.json"))["metrics"]["score"]
    ok = g[g.decision == "approve"]
    pick_all = g.loc[g.fold_score.idxmax()]
    pick_gate = ok.loc[ok.fold_score.idxmax()] if len(ok) and ok.fold_score.max() > base else None
    # the column set behind a pick: an experiment that only changes model settings shares its columns with another
    cols = lambda r: "baseline" if r is None else (lambda n: "baseline" if n == "baseline" else f"{s}_{n}")(r.same_as or r.experiment)
    y = pd.read_parquet(f"{ROOT}/transfer/{case}/frames/y_hold.parquet")["y"].to_numpy()
    idx = [BOOT.integers(0, len(y), len(y)) for _ in range(300)]
    a, b = hold_auc(case, cols(pick_all), y, idx), hold_auc(case, cols(pick_gate), y, idx)
    row = dict(session=s, case=case, experiments=len(g), judged=int((g.gain != "").sum()), skipped=int((g.decision == "skip").sum()),
               tokens_all=int(g.tokens.sum()), tokens_skipped=int(g.tokens[g.decision == "skip"].sum()),
               pick_autofit=pick_all.experiment, pick_gated="baseline" if pick_gate is None else pick_gate.experiment,
               columns_autofit=cols(pick_all), columns_gated=cols(pick_gate), holdout_rows=len(y))
    for m in sorted(set(a) & set(b)):  # gated minus Autofit's: negative means the gate lost AUC on new rows
        d = b[m][1] - a[m][1]
        row.update({f"{m}_autofit": round(a[m][0], 5), f"{m}_gated": round(b[m][0], 5), f"{m}_diff": round(b[m][0] - a[m][0], 5),
                    f"{m}_lo": round(np.percentile(d, 2.5), 5), f"{m}_hi": round(np.percentile(d, 97.5), 5)})
    summary.append(row)
pd.concat(detail).to_csv(f"{ROOT}/transfer/gate/replay_experiments.csv", index=False)
out = pd.DataFrame(summary)
out.to_csv(f"{ROOT}/transfer/gate/replay.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print(out.T.to_string())
