"""Experiment template (multi-table).

Extra tables are available via ExtraTablesTransformer. Subclass it
and override build_features() to engineer features from lookup tables:

    from autofit.core import ExtraTablesTransformer

    class MyFeatures(ExtraTablesTransformer):
        def build_features(self, X, extra_tables):
            table = extra_tables["previous_legs"]
            ...  # join a keyed table on its key; learn from a reference table whole
            return features

    pipeline = Pipeline([
        ("features", MyFeatures(extra_tables=extra_tables, join_keys=join_keys)),
        ("model", get_model("tabpfn")),
    ])

Extra tables are stored inside the transformer and survive clone() during
cross-validation and serialization for deployment. Always pass
join_keys=join_keys: a keyed table then reaches build_features() with only
the rows of the entities being transformed.
"""
import pandas as pd
from sklearn.pipeline import Pipeline

from autofit.core import ExtraTablesTransformer, evaluate, get_model, load_table

# Load extra tables
previous_legs = load_table("/Users/fernandocucci/.autofit/sessions/806daf/work/data/previous_legs.csv")
origin_departures = load_table("/Users/fernandocucci/.autofit/sessions/806daf/work/data/origin_departures.csv")
dest_arrivals = load_table("/Users/fernandocucci/.autofit/sessions/806daf/work/data/dest_arrivals.csv")
extra_tables = {"previous_legs": previous_legs, "origin_departures": origin_departures, "dest_arrivals": dest_arrivals}
# The column each table joins to the rows on; a table not named is reference data.
join_keys = {"previous_legs": "id", "origin_departures": "id", "dest_arrivals": "id"}

pipeline = Pipeline([
    ("model", get_model(
        "tabpfn",
        inference_config={
            "PREPROCESS_TRANSFORMS": [
                {
                    "name": "none",
                    "categorical_name": "ordinal",
                    "append_original": False,
                    "differentiable": False,
                    "global_transformer_name": None,
                    "max_features_per_estimator": 2048,
                    "max_onehot_cardinality": None,
                    "random_sign_flip_numericals": True,
                },
                {
                    "name": "safepower",
                    "categorical_name": "ordinal_shuffled",
                    "append_original": False,
                    "differentiable": False,
                    "global_transformer_name": None,
                    "max_features_per_estimator": 2048,
                    "max_onehot_cardinality": None,
                    "random_sign_flip_numericals": True,
                },
            ],
        },
    )),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target="target",
    task="classification",
    metric="roc_auc",
    experiment_name="portfolio_preprocess",
    description="Portfolio: TabPFN-4's first two preprocessing pipelines only (none / safepower), 2 estimators each.",
    based_on="baseline",
    single_fold=False,
    # The folds come from the data's `fold` column.
    timeout=1800,
)
