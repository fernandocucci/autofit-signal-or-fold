"""TabPFN-4, with Autofit's own model settings, on the fold and the 100k holdout for chosen column sets.
Each run costs TabPFN tokens (about 55k on the attrition case). Run with autofit-python.
Usage: autofit-python src/transfer_tabpfn.py <case> baseline edfc58_005_peer_pay ... [--hold-only]   # --hold-only: fewer tokens
"""
import os, sys, time
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from autofit.core import get_model

HOLD_ONLY = "--hold-only" in sys.argv and not sys.argv.remove("--hold-only")
HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "transfer", sys.argv.pop(1))
F, P = f"{HERE}/frames", f"{HERE}/preds"
y = {k: pd.read_parquet(f"{F}/y_{k}.parquet")["y"].to_numpy() for k in ["train", "val", "hold"]}
for name in sys.argv[1:]:
    if os.path.exists(f"{P}/tabpfn4__{name}__hold.npy"):
        continue
    tr, va, ho = (pd.read_parquet(f"{F}/{name}__{k}.parquet") for k in ["train", "val", "hold"])
    t0 = time.time()
    m = get_model("tabpfn", random_state=0).fit(tr, y["train"])  # same seed for every set: paired comparison
    if HOLD_ONLY:
        p = m.predict_proba(ho)[:, 1]
        np.save(f"{P}/tabpfn4__{name}__hold.npy", p)
        print(f"tabpfn4 {name}: hold {roc_auc_score(y['hold'], p):.5f} ({time.time()-t0:.0f}s)", flush=True)
        continue
    p = m.predict_proba(pd.concat([va, ho], ignore_index=True))[:, 1]
    np.save(f"{P}/tabpfn4__{name}__val.npy", p[:len(va)]); np.save(f"{P}/tabpfn4__{name}__hold.npy", p[len(va):])
    print(f"tabpfn4 {name}: val {roc_auc_score(y['val'], p[:len(va)]):.5f} hold {roc_auc_score(y['hold'], p[len(va):]):.5f} ({time.time()-t0:.0f}s)", flush=True)
