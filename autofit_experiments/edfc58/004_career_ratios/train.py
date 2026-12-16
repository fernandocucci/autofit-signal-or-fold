"""Career ratio features."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from autofit.core import evaluate, get_model


class CareerRatios(BaseEstimator, TransformerMixin):
    """Row-wise ratios between career columns (no fitting needed)."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        num = lambda c: pd.to_numeric(X[c], errors="coerce").astype(float)
        yac, tot = num("years_at_company"), num("total_working_years")
        X["tenure_share"] = yac / (tot + 1.0)
        X["promo_stall"] = num("years_since_promotion") / (yac + 1.0)
        X["years_per_employer"] = tot / (num("num_prior_companies") + 1.0)
        X["career_start_age"] = num("age") - tot
        X["income_per_level"] = num("monthly_income") / num("job_level").clip(lower=1)
        X["income_per_year_exp"] = num("monthly_income") / (tot + 1.0)
        return X


pipeline = Pipeline([
    ("ratios", CareerRatios()),
    ("model", get_model("tabpfn")),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target="target",
    task="classification",
    metric="roc_auc",
    experiment_name="career_ratios",
    description="Adds six combined career measures: share of the career spent at this company, time since last promotion compared with time at the company, average years per employer, age when the career started, pay per job level, and pay per year of experience. These spell out relationships the model would otherwise have to work out from two columns at once.",
    based_on="baseline",
    single_fold=True,
    n_repeats=1,
    n_splits=8,
    timeout=1800,
)
