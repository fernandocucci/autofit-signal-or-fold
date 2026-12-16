import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from autofit.core import ExtraTablesTransformer, evaluate, get_model, load_table

# Load extra tables
original = load_table("/Users/fernandocucci/.autofit/sessions/676493/work/data/original.csv")
extra_tables = {"original": original}
join_keys = {}


class PairProducts(BaseEstimator, TransformerMixin):
    """Adds three products of driver columns (domain-chosen pairs)."""

    PAIRS = [
        ("burnout_score", "overtime_hours_per_week"),
        ("manager_support_score", "overtime_hours_per_week"),
        ("burnout_score", "engagement_score"),
    ]

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for a, b in self.PAIRS:
            va = pd.to_numeric(X[a], errors="coerce")
            vb = pd.to_numeric(X[b], errors="coerce")
            X[f"{a}_x_{b}"] = va * vb
        return X


pipeline = Pipeline([
    ("pairs", PairProducts()),
    ("model", get_model("tabpfn")),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target="target",
    task="classification",
    metric="roc_auc",
    experiment_name="user_pairwise_products",
    description=(
        "Requested by the user: add three columns that multiply two drivers together "
        "(burnout x overtime, manager support x overtime, burnout x engagement). "
        "Slightly deeper trees beat the simplest ones on the full data, which hints that "
        "some effects depend on two columns at once, e.g. overtime may hurt more when "
        "burnout is high. The products hand that combined effect to the model directly."
    ),
    based_on="baseline",
    single_fold=True,
    n_repeats=1,
    n_splits=8,
    timeout=1800,
)
