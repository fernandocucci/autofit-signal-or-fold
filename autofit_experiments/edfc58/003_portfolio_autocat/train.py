"""Experiment template."""
from sklearn.pipeline import Pipeline

from autofit.core import evaluate, get_model

pipeline = Pipeline([
    ("model", get_model(
        "tabpfn",
        categorical_features=["job_level", "stock_option_level", "num_prior_companies", "performance_rating"],
    )),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target="target",
    task="classification",
    metric="roc_auc",
    experiment_name="portfolio_autocat",
    description="Portfolio: mark integer code columns as categorical: ['job_level', 'stock_option_level', 'num_prior_companies', 'performance_rating'].",
    based_on="baseline",
    single_fold=True,
    n_repeats=1,
    n_splits=8,
    timeout=1800,
)
