"""The models that are not TabPFN: each fits on one frame and returns a score per row of the others."""
import numpy as np, pandas as pd


def align(parts):
    """The same category codes in every frame: text and boolean columns become one categorical dtype."""
    both = pd.concat(parts, ignore_index=True)
    for c in both.columns:
        if both[c].dtype == object or str(both[c].dtype) in ("str", "string", "bool", "category"):
            both[c] = both[c].astype(str).astype("category")
    cuts = np.cumsum([0] + [len(p) for p in parts])
    return [both[a:b] for a, b in zip(cuts, cuts[1:])]


def xgbes(tr, ytr, parts, verbose=True, folds=1):
    """XGBoost with the tree count picked per column set inside the training rows, 5 seeds averaged.

    folds=1 picks it by early stopping on one inner 20%. On small tables that stop is noisy (it can end after
    a handful of trees), so folds=5 takes the best point of the AUC curve averaged over 5 inner folds.
    """
    import xgboost
    from sklearn.model_selection import StratifiedKFold, train_test_split
    kw = dict(max_depth=2, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
              enable_categorical=True, tree_method="hist", n_jobs=8)
    if folds == 1:
        a, b, ya, yb = train_test_split(tr, ytr, test_size=0.2, stratify=ytr, random_state=0)
        best = xgboost.XGBClassifier(n_estimators=5000, early_stopping_rounds=200, eval_metric="auc", random_state=0, **kw
                                     ).fit(a, ya, eval_set=[(b, yb)], verbose=False).best_iteration
    else:
        curves = []
        for i, j in StratifiedKFold(folds, shuffle=True, random_state=0).split(tr, ytr):
            m = xgboost.XGBClassifier(n_estimators=1500, eval_metric="auc", random_state=0, **kw
                                      ).fit(tr.iloc[i], ytr[i], eval_set=[(tr.iloc[j], ytr[j])], verbose=False)
            curves.append(m.evals_result()["validation_0"]["auc"])
        best = int(np.argmax(np.mean(curves, axis=0)))
    if verbose:
        print("  trees:", best, flush=True)
    out = [0] * len(parts)
    for seed in range(5):
        m = xgboost.XGBClassifier(n_estimators=int(best * 1.25) + 1, random_state=seed, **kw).fit(tr, ytr)
        for i, part in enumerate(parts):
            out[i] = out[i] + m.predict(part, output_margin=True) / 5
    return out
