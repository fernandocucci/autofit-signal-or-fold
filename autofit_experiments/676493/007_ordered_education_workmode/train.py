import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from autofit.core import ExtraTablesTransformer, evaluate, get_model, load_table

# Load extra tables
original = load_table("/Users/fernandocucci/.autofit/sessions/676493/work/data/original.csv")
extra_tables = {"original": original}
join_keys = {}

EDU = {"High School": 0.0, "Bachelors": 1.0, "Masters": 2.0, "PhD": 3.0}
MODE = {"Remote": 0.0, "Hybrid": 1.0, "Onsite": 2.0}


class OrderedCodes(BaseEstimator, TransformerMixin):
    """Replace education level and work mode with numbers in their natural order."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X["education_level"] = X["education_level"].map(
            lambda v: EDU.get(v, np.nan) if not pd.isna(v) else np.nan).astype(float)
        X["work_mode"] = X["work_mode"].map(
            lambda v: MODE.get(v, np.nan) if not pd.isna(v) else np.nan).astype(float)
        return X


pipeline = Pipeline([
    ("ordered", OrderedCodes()),
    ("model", get_model("tabpfn")),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target="target",
    task="classification",
    metric="roc_auc",
    experiment_name="ordered_education_workmode",
    description=(
        "Turn two text columns into numbers that follow their natural order: education "
        "(High School 0, Bachelors 1, Masters 2, PhD 3) and work mode by time in the "
        "office (Remote 0, Hybrid 1, Onsite 2). Otherwise the model sees them as "
        "unordered labels; with the order built in, it can read 'more office time' "
        "or 'more education' as one direction."
    ),
    based_on="baseline",
    single_fold=True,
    n_repeats=1,
    n_splits=8,
    timeout=1800,
)
