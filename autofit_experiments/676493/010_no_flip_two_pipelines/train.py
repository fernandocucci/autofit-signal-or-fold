import pandas as pd
from sklearn.pipeline import Pipeline

from autofit.core import ExtraTablesTransformer, evaluate, get_model, load_table

# Load extra tables
original = load_table("/Users/fernandocucci/.autofit/sessions/676493/work/data/original.csv")
extra_tables = {"original": original}
join_keys = {}

pipelines = [
    {"name": name, "categorical_name": categorical_name,
     "append_original": False, "differentiable": False,
     "global_transformer_name": None, "max_features_per_estimator": 2048,
     "max_onehot_cardinality": None, "random_sign_flip_numericals": False}
    for name, categorical_name in [
        ("none", "ordinal"),
        ("safepower", "ordinal_shuffled"),
    ]
]

pipeline = Pipeline([
    ("model", get_model("tabpfn", inference_config={"PREPROCESS_TRANSFORMS": pipelines})),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target="target",
    task="classification",
    metric="roc_auc",
    experiment_name="no_flip_two_pipelines",
    description=(
        "Combines the two best settings so far: the model keeps only its first two ways "
        "of preparing the numbers (unchanged and power-adjusted), two sub-models each, "
        "as in the portfolio_preprocess run, and it no longer randomly flips the sign "
        "of number columns. Checks whether the two small gains add up."
    ),
    based_on="008_no_sign_flip",
    single_fold=True,
    n_repeats=1,
    n_splits=8,
    timeout=1800,
)
