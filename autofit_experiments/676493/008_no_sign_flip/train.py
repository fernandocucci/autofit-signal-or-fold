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
        ("squashing_scaler_default", "ordinal_shuffled"),
        ("quantile_norm", "ordinal"),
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
    experiment_name="no_sign_flip",
    description=(
        "Same model as the baseline, but it no longer randomly flips the sign of number "
        "columns (a trick it uses to make its four internal sub-models differ). Here "
        "each strong driver pushes in one clear direction and overtime is lopsided, "
        "so showing the columns as they are may give a cleaner picture."
    ),
    based_on="baseline",
    single_fold=True,
    n_repeats=1,
    n_splits=8,
    timeout=1800,
)
