import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from autofit.core import ExtraTablesTransformer, evaluate, get_model, load_table

# Load extra tables
previous_legs = load_table("/Users/fernandocucci/.autofit/sessions/94f9be/work/data/previous_legs.csv")
origin_departures = load_table("/Users/fernandocucci/.autofit/sessions/94f9be/work/data/origin_departures.csv")
dest_arrivals = load_table("/Users/fernandocucci/.autofit/sessions/94f9be/work/data/dest_arrivals.csv")
extra_tables = {"previous_legs": previous_legs, "origin_departures": origin_departures, "dest_arrivals": dest_arrivals}
# The column each table joins to the rows on; a table not named is reference data.
join_keys = {"previous_legs": "id", "origin_departures": "id", "dest_arrivals": "id"}

CUTOFF = -120  # the prediction is made 2 hours before scheduled departure
MIN_TURN = 35  # typical shortest time on the ground between two legs, in minutes


class FlightFeatures(ExtraTablesTransformer):
    """Features of the aircraft's earlier legs; one output row per input row."""

    def build_features(self, X, extra_tables):
        out = X.copy()
        self.add_legs(out, extra_tables["previous_legs"])
        return out.drop(columns="id")

    def add_legs(self, out, legs):
        ids = out["id"].to_numpy()
        legs = legs.drop_duplicates(["id", "legs_back"])
        leg = {}
        for k in (1, 2, 3):
            t = legs[legs["legs_back"] == k].set_index("id").reindex(ids)
            leg[k] = {
                c: pd.to_numeric(t[c], errors="coerce").to_numpy(dtype=float)
                for c in ["leg_sched_dep_min", "leg_sched_arr_min",
                          "leg_actual_dep_min", "leg_actual_arr_min"]
            }
            leg[k]["origin"] = t["leg_origin"].to_numpy(dtype=object)
            leg[k]["dest"] = t["leg_dest"].to_numpy(dtype=object)

        out["legs_known"] = sum(
            np.isfinite(leg[k]["leg_sched_dep_min"]).astype(float) for k in (1, 2, 3)
        )
        # Walk the legs forward in time and carry any lateness along.
        ready = np.full(len(out), np.nan)  # earliest time the aircraft can leave again
        last_seen_delay = np.full(len(out), np.nan)
        for k in (3, 2, 1):
            sd, sa = leg[k]["leg_sched_dep_min"], leg[k]["leg_sched_arr_min"]
            ad, aa = leg[k]["leg_actual_dep_min"], leg[k]["leg_actual_arr_min"]
            now = np.where(np.isfinite(sd), CUTOFF, np.nan)
            # Not left yet: leaves at the schedule, when ready, or now, whichever is last.
            guess = np.where(np.isfinite(sd), np.fmax(np.fmax(sd, ready), now), np.nan)
            dep = np.where(np.isfinite(ad), ad, guess)
            # Not landed yet: departure plus planned duration, but never in the past.
            arr = np.where(np.isfinite(aa), aa, np.fmax(dep + (sa - sd), now))
            ready = np.where(np.isfinite(arr), arr + MIN_TURN, ready)
            last_seen_delay = np.where(np.isfinite(ad), ad - sd, last_seen_delay)
            last_seen_delay = np.where(np.isfinite(aa), aa - sa, last_seen_delay)
            out[f"leg{k}_dep_delay"] = ad - sd
            out[f"leg{k}_arr_delay"] = aa - sa
            out[f"leg{k}_est_arr_delay"] = arr - sa
            out[f"leg{k}_sched_dep"] = sd
            out[f"leg{k}_sched_arr"] = sa
            out[f"leg{k}_minutes"] = sa - sd
        out["last_seen_delay"] = last_seen_delay
        out["est_spare_minutes"] = -ready
        out["est_knock_on_delay"] = np.where(np.isfinite(ready), np.maximum(ready, 0), np.nan)

        one, two = leg[1], leg[2]
        # Minutes the incoming flight is past its planned departure without having left.
        out["incoming_overdue"] = np.where(
            np.isfinite(one["leg_actual_dep_min"]), np.nan,
            CUTOFF - one["leg_sched_dep_min"])
        out["incoming_status"] = np.select(
            [np.isnan(one["leg_sched_dep_min"]), np.isfinite(one["leg_actual_arr_min"]),
             np.isfinite(one["leg_actual_dep_min"])],
            ["none", "landed", "flying"], "waiting")
        out["incoming_from"] = one["origin"]
        out["plane_elsewhere"] = np.where(
            np.isnan(one["leg_sched_dep_min"]), np.nan,
            (one["dest"] != out["origin"].to_numpy(dtype=object)).astype(float))
        out["spare_before_incoming"] = one["leg_sched_dep_min"] - two["leg_sched_arr_min"]


pipeline = Pipeline([
    ("features", FlightFeatures(extra_tables=extra_tables, join_keys=join_keys)),
    ("model", get_model("tabpfn", categorical_features=[
        "airline", "origin", "dest", "route", "incoming_from", "incoming_status"],
        inference_config={"PREPROCESS_TRANSFORMS": [
            {"name": name, "categorical_name": categorical_name,
             "append_original": False, "differentiable": False,
             "global_transformer_name": None, "max_features_per_estimator": 2048,
             "max_onehot_cardinality": None, "random_sign_flip_numericals": True}
            for name, categorical_name in [
                ("none", "ordinal"),
                ("safepower", "ordinal_shuffled"),
            ]
        ]})),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target="target",
    task="classification",
    metric="roc_auc",
    experiment_name="two_number_views",
    description=(
        "Keeps the same columns, but changes how numbers are rescaled inside the model. "
        "Instead of four different rescalings it uses two, each twice: the original "
        "numbers, and a gentle version that tames extreme values. Long delays are rare "
        "but important, and some rescalings blur them."
    ),
    based_on="006_codes_as_labels",
    single_fold=False,
    # The folds come from the data's `fold` column.
    timeout=1800,
)
