import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from autofit.core import ExtraTablesTransformer, evaluate, get_model, load_table

# Load extra tables
original = load_table("/Users/fernandocucci/.autofit/sessions/676493/work/data/original.csv")
extra_tables = {"original": original}
# The column each table joins to the rows on; a table not named is reference data.
join_keys = {}

SMOOTH = 30.0   # pull small groups toward the overall leave rate
N_BINS = 20     # number-valued columns are cut into 20 equal-count ranges of original


class OriginalRates(ExtraTablesTransformer):
    """For each column, the share of employees who left in `original` with the
    same value (text / few-valued columns) or a value in the same range
    (number columns). Learned only from the reference table, never from train."""

    def _tables(self, extra_tables):
        if getattr(self, "maps_", None) is not None:
            return self.maps_
        o = extra_tables["original"].copy()
        yo = (o.pop("attrition").astype(str) == "Yes").astype(float)
        prior = float(yo.mean())
        maps = {}
        for c in o.columns:
            col = o[c]
            if col.dtype == object or col.dtype == bool or col.nunique() <= 15:
                key = col.astype(str)
                g = yo.groupby(key).agg(["sum", "count"])
                rate = (g["sum"] + SMOOTH * prior) / (g["count"] + SMOOTH)
                maps[c] = ("exact", rate.to_dict(), None)
            else:
                v = pd.to_numeric(col, errors="coerce")
                edges = np.unique(np.nanquantile(v, np.linspace(0, 1, N_BINS + 1)[1:-1]))
                b = np.searchsorted(edges, v.to_numpy(), side="right")
                g = yo.groupby(b).agg(["sum", "count"])
                rate = (g["sum"] + SMOOTH * prior) / (g["count"] + SMOOTH)
                maps[c] = ("bins", rate.to_dict(), edges)
        self.maps_ = (prior, maps)
        return self.maps_

    def build_features(self, X, extra_tables):
        prior, maps = self._tables(extra_tables)
        out = X.copy()
        for c, (kind, rate, edges) in maps.items():
            if c not in X.columns:
                continue
            if kind == "exact":
                vals = X[c].map(lambda v: "nan" if pd.isna(v) else str(v))
                out[f"orig_rate_{c}"] = vals.map(lambda k: rate.get(k, prior)).astype(float)
            else:
                v = pd.to_numeric(X[c], errors="coerce").to_numpy(dtype=float)
                b = np.searchsorted(edges, v, side="right")
                r = np.array([rate.get(int(i), prior) for i in b], dtype=float)
                r[np.isnan(v)] = prior
                out[f"orig_rate_{c}"] = r
        return out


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
    ("orig_rates", OriginalRates(extra_tables=extra_tables, join_keys=join_keys)),
    ("model", get_model("tabpfn", inference_config={"PREPROCESS_TRANSFORMS": pipelines})),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target="target",
    task="classification",
    metric="roc_auc",
    experiment_name="no_flip_original_rates",
    description=(
        "Combines the two most useful changes so far: the leave-rate columns learned "
        "from the original table (how often people with the same value left there) "
        "and the model setting that stops randomly flipping the sign of number "
        "columns. Checks whether their small gains add up."
    ),
    based_on="006_original_value_rates",
    single_fold=True,
    n_repeats=1,
    n_splits=8,
    timeout=1800,
)
