"""Full-data gradient boosting: the strong baseline and the other half of the stack.

Holdout H = 100,000 train rows outside the 50k Autofit sample. It scores every model
and tunes the blend weight; no model that predicts H has trained on it.
"""
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

d = pd.read_csv("data/train.csv"); t = pd.read_csv("data/test.csv")
s_ids = set(pd.read_csv("data/train_50k.csv").id)
rest = d[~d.id.isin(s_ids)]
H = rest.sample(100_000, random_state=0).sort_values("id")
H.to_csv("data/holdout_100k.csv", index=False)
tr = d[~d.id.isin(set(H.id))]

def X(df):
    x = df.drop(columns=[c for c in ("id", "attrition") if c in df]).copy()
    for c in x.select_dtypes("object"): x[c] = pd.Categorical(x[c], categories=sorted(d[c].unique()))
    return x
y = lambda df: (df.attrition == "Yes").astype(int)

params = dict(learning_rate=0.05, max_depth=2, subsample=0.8, colsample_bytree=0.8, enable_categorical=True,
              tree_method="hist", max_cat_to_onehot=30, eval_metric="auc")
m = XGBClassifier(n_estimators=6000, early_stopping_rounds=200, **params)
m.fit(X(tr), y(tr), eval_set=[(X(H), y(H))], verbose=False)
n = m.best_iteration + 1
pH = m.predict_proba(X(H))[:, 1]
print(f"xgboost depth 2, {len(tr):,} rows, {n} trees: holdout AUC {roc_auc_score(y(H), pH):.5f}")
m50 = XGBClassifier(n_estimators=min(n, 800), **params).fit(X(d[d.id.isin(s_ids)]), y(d[d.id.isin(s_ids)]))
print(f"xgboost depth 2, 50,000 rows: holdout AUC {roc_auc_score(y(H), m50.predict_proba(X(H))[:, 1]):.5f}")
full = XGBClassifier(n_estimators=int(n * 1.15), **params).fit(X(d), y(d))
pd.DataFrame({"id": H.id, "xgb": pH}).to_csv("submissions/holdout_xgb.csv", index=False)
pd.DataFrame({"id": t.id, "attrition": full.predict_proba(X(t))[:, 1]}).to_csv("submissions/xgb_full.csv", index=False, float_format="%.6f")
