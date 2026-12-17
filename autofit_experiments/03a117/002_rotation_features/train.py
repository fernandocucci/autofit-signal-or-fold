"""Inbound aircraft rotation features from previous_legs."""
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from autofit.core import ExtraTablesTransformer, evaluate, get_model, load_table

# Load extra tables
previous_legs = load_table("/Users/fernandocucci/.autofit/sessions/03a117/work/data/previous_legs.csv")
origin_departures = load_table("/Users/fernandocucci/.autofit/sessions/03a117/work/data/origin_departures.csv")
dest_arrivals = load_table("/Users/fernandocucci/.autofit/sessions/03a117/work/data/dest_arrivals.csv")
extra_tables = {"previous_legs": previous_legs, "origin_departures": origin_departures, "dest_arrivals": dest_arrivals}
# The column each table joins to the rows on; a table not named is reference data.
join_keys = {"previous_legs": "id", "origin_departures": "id", "dest_arrivals": "id"}

CUTOFF = -120.0  # minutes relative to scheduled departure
MIN_TURN = 30.0  # rough minimum ground time between two legs


def rotation_features(ids, legs):
    """One row per id: state of each previous leg and the projected inbound arrival."""
    out = pd.DataFrame(index=pd.Index(ids, name="id"))
    legs = legs.drop_duplicates(["id", "legs_back"]).set_index("id")
    out["n_prev_legs"] = legs.groupby(level=0).size().reindex(out.index).fillna(0).astype(float)

    ready = pd.Series(np.nan, index=out.index)  # when the aircraft can leave again
    for k in (3, 2, 1):
        leg = legs[legs["legs_back"] == k].reindex(out.index)
        sd = leg["leg_sched_dep_min"].astype(float)
        sa = leg["leg_sched_arr_min"].astype(float)
        ad = leg["leg_actual_dep_min"].astype(float)
        aa = leg["leg_actual_arr_min"].astype(float)
        block = sa - sd
        # Not departed yet: it leaves after the cutoff, its schedule, and the
        # projected end of the leg before it.
        not_before = np.fmax(np.fmax(sd, CUTOFF), ready)
        est_dep = ad.fillna(not_before.where(sd.notna()))
        est_arr = aa.fillna(np.fmax(est_dep + block, CUTOFF))
        ready = est_arr + MIN_TURN

        p = f"leg{k}_"
        out[p + "sched_dep"] = sd
        out[p + "sched_arr"] = sa
        out[p + "block"] = block
        out[p + "dep_delay"] = ad - sd
        out[p + "arr_delay"] = aa - sa
        out[p + "est_dep_delay"] = est_dep - sd
        out[p + "est_arr_delay"] = est_arr - sa
        # 0 = not departed, 1 = in the air, 2 = landed
        out[p + "status"] = (ad.notna().astype(float) + aa.notna().astype(float)).where(sd.notna())
        # Minutes past the scheduled time with nothing recorded at the cutoff
        out[p + "dep_overdue"] = (CUTOFF - sd).clip(lower=0).where(ad.isna())
        out[p + "arr_overdue"] = (CUTOFF - sa).clip(lower=0).where(aa.isna())

        if k == 1:
            out["sched_turn"] = -sa
            out["est_turn"] = -est_arr
            out["turn_shortfall"] = (est_arr + MIN_TURN).clip(lower=0)
            out["inbound_dest"] = leg["leg_dest"]
    delays = out[[f"leg{k}_est_arr_delay" for k in (1, 2, 3)]]
    out["legs_est_delay_max"] = delays.max(axis=1)
    out["legs_est_delay_mean"] = delays.mean(axis=1)
    return out


class FlightFeatures(ExtraTablesTransformer):
    def build_features(self, X, extra_tables):
        X = X.copy()
        ids = X["id"].to_numpy()
        rot = rotation_features(pd.unique(ids), extra_tables["previous_legs"]).loc[ids]
        rot.index = X.index
        rot["inbound_other_airport"] = (
            (rot["inbound_dest"] != X["origin"]).astype(float).where(rot["inbound_dest"].notna())
        )
        rot = rot.drop(columns="inbound_dest")
        return pd.concat([X.drop(columns="id"), rot], axis=1)


pipeline = Pipeline([
    ("features", FlightFeatures(extra_tables=extra_tables, join_keys=join_keys)),
    ("model", get_model("tabpfn")),
])

if __name__ == "__main__":
    evaluate(
        pipeline,
        data_path="train.csv",
        target="target",
        task="classification",
        metric="roc_auc",
        experiment_name="rotation_features",
        description="Features of the aircraft's previous 3 legs: delays, status at the cutoff, overdue minutes, "
                    "and the inbound arrival projected through the chain; id is dropped (a lookup key, not a feature)",
        based_on="baseline",
        single_fold=False,
        # The folds come from the data's `fold` column.
        timeout=1800,
    )
