"""Stage 2: score each Autofit column set with a model that is not TabPFN.

Usage: python src/transfer_models.py <case> xgb | xgbes   (case: attrition | flights)
Reads transfer/<case>/frames, writes transfer/<case>/preds/<model>__<experiment>__{val,hold}.npy
"""
import glob, os, sys, time
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import models

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "transfer", sys.argv.pop(1))
F, P = f"{HERE}/frames", f"{HERE}/preds"
os.makedirs(P, exist_ok=True)
kind = sys.argv[1]
y = {k: pd.read_parquet(f"{F}/y_{k}.parquet")["y"].to_numpy() for k in ["train", "val", "hold"]}
names = sorted({os.path.basename(p).split("__")[0] for p in glob.glob(f"{F}/*__train.parquet")},
               key=lambda n: (n != "baseline", n))


def load(name):
    return models.align([pd.read_parquet(f"{F}/{name}__{k}.parquet") for k in ["train", "val", "hold"]])


def xgb(tr, va, ho):
    import xgboost
    out = [0, 0]
    for seed in range(5):  # same settings for every column set; 5 seeds averaged
        m = xgboost.XGBClassifier(n_estimators=1500, max_depth=2, learning_rate=0.05, subsample=0.8,
                                  colsample_bytree=0.8, enable_categorical=True, tree_method="hist",
                                  random_state=seed, n_jobs=8).fit(tr, y["train"])
        for i, part in enumerate([va, ho]):
            out[i] = out[i] + m.predict(part, output_margin=True) / 5
    return out


def xgbes(tr, va, ho):
    return models.xgbes(tr, y["train"], [va, ho])


tag = kind
for name in (names[::-1] if os.environ.get("ORDER") == "reverse" else names):  # a second worker can start from the end
    if os.path.exists(f"{P}/{tag}__{name}__hold.npy"):
        continue
    t0 = time.time()
    pv, ph = {"xgb": xgb, "xgbes": xgbes}[kind](*load(name))
    np.save(f"{P}/{tag}__{name}__val.npy", pv); np.save(f"{P}/{tag}__{name}__hold.npy", ph)
    print(f"{tag} {name}: val {roc_auc_score(y['val'], pv):.5f} hold {roc_auc_score(y['hold'], ph):.5f} ({time.time()-t0:.0f}s)", flush=True)
