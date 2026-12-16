import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from autofit.core import ExtraTablesTransformer, evaluate, get_model, load_table

# Load extra tables
original = load_table("/Users/fernandocucci/.autofit/sessions/676493/work/data/original.csv")
extra_tables = {"original": original}
join_keys = {}


class LogRegScore(BaseEstimator, TransformerMixin):
    """Adds the logistic-regression log-odds of leaving as one column.

    Training rows get out-of-fold scores (5 inner folds), so their column is no
    more accurate than it will be on new rows; other rows use a model fit on
    all training rows.
    """

    def _make(self, X):
        cats = [c for c in X.columns if X[c].dtype == object]
        nums = [c for c in X.columns if c not in cats]
        self.cats_, self.nums_ = cats, nums
        prep = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore"), cats),
            ("num", make_pipeline(StandardScaler()), nums),
        ])
        return make_pipeline(prep, LogisticRegression(C=1.0, max_iter=2000))

    def _prep(self, X):
        X = X.copy()
        for c in X.columns:
            if X[c].dtype == bool:
                X[c] = X[c].astype(float)
        for c in X.columns:
            if X[c].dtype == object:
                X[c] = X[c].fillna("missing").astype(str)
            else:
                X[c] = pd.to_numeric(X[c], errors="coerce")
                X[c] = X[c].fillna(self.medians_.get(c, 0.0))
        return X

    def fit(self, X, y):
        Xn = X.copy()
        for c in Xn.columns:
            if Xn[c].dtype == bool:
                Xn[c] = Xn[c].astype(float)
        self.medians_ = {c: float(pd.to_numeric(Xn[c], errors="coerce").median())
                         for c in Xn.columns if Xn[c].dtype != object}
        Xp = self._prep(X)
        self.model_ = self._make(Xp).fit(Xp, y)
        self.pos_ = list(self.model_.classes_).index("Yes") if "Yes" in self.model_.classes_ else 1
        return self

    def fit_transform(self, X, y):
        self.fit(X, y)
        Xp = self._prep(X)
        cv = StratifiedKFold(5, shuffle=True, random_state=0)
        p = cross_val_predict(clone(self._make(Xp)), Xp, y, cv=cv,
                              method="decision_function")
        sign = 1.0 if self.pos_ == 1 else -1.0
        return X.assign(logreg_score=sign * p)

    def transform(self, X):
        Xp = self._prep(X[self.cats_ + self.nums_])
        p = self.model_.decision_function(Xp)
        sign = 1.0 if self.pos_ == 1 else -1.0
        return X.assign(logreg_score=sign * p)


pipeline = Pipeline([
    ("logreg", LogRegScore()),
    ("model", get_model("tabpfn")),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target="target",
    task="classification",
    metric="roc_auc",
    experiment_name="user_logreg_score",
    description=(
        "Requested by the user: add one column holding a simple straight-line model's "
        "(logistic regression) score for how likely each employee is to leave. The "
        "data's signal is mostly a sum of separate effects, which this simple model "
        "captures well, so handing TabPFN that sum directly could help it. The simple "
        "model is fit only on each round's training rows; on those rows the score "
        "comes from copies that never saw the row, so it is not over-optimistic."
    ),
    based_on="baseline",
    single_fold=True,
    n_repeats=1,
    n_splits=8,
    timeout=1800,
)
