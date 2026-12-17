"""Rotation and airport features plus calendar and clock features."""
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


def airport_conditions(ids, airline, table, delay_col, airline_col, prefix):
    """One row per id: delays at one airport in the 2 hours before the cutoff.

    `airline` is the flight's own airline, indexed by id.
    """
    index = pd.Index(ids, name="id")
    out = pd.DataFrame(index=index)
    t = pd.DataFrame({
        "id": table["id"].to_numpy(),
        "ago": table["minutes_before_cutoff"].to_numpy(dtype=float),
        "delay": table[delay_col].to_numpy(dtype=float),
        "carrier": table[airline_col].to_numpy(),
    })
    t["pos"] = t["delay"].clip(lower=0)
    t["late15"] = (t["delay"] >= 15).astype(float).where(t["delay"].notna())
    t["late60"] = (t["delay"] >= 60).astype(float).where(t["delay"].notna())
    same = t["carrier"].to_numpy() == t["id"].map(airline).to_numpy()
    subsets = {
        "all": t,
        "last30": t[t["ago"] < 30],
        "last60": t[t["ago"] < 60],
        "prev60": t[t["ago"] >= 60],
        "own": t[same],
        "own_last60": t[same & (t["ago"] < 60).to_numpy()],
    }
    for name, part in subsets.items():
        g = part.groupby("id")
        p = f"{prefix}_{name}_"
        out[p + "n"] = g.size().reindex(index).fillna(0).astype(float)
        out[p + "mean"] = g["delay"].mean().reindex(index)
        out[p + "median"] = g["delay"].median().reindex(index)
        out[p + "pos_mean"] = g["pos"].mean().reindex(index)
        out[p + "late15"] = g["late15"].mean().reindex(index)
        if name in ("all", "own"):
            out[p + "max"] = g["delay"].max().reindex(index)
            out[p + "std"] = g["delay"].std().reindex(index)
            out[p + "late60"] = g["late60"].mean().reindex(index)
    out[f"{prefix}_trend_mean"] = out[f"{prefix}_last60_mean"] - out[f"{prefix}_prev60_mean"]
    out[f"{prefix}_trend_late15"] = out[f"{prefix}_last60_late15"] - out[f"{prefix}_prev60_late15"]
    out[f"{prefix}_own_share"] = out[f"{prefix}_own_n"] / out[f"{prefix}_all_n"].replace(0, np.nan)
    return out


# US holidays around April to June in the 2019 calendar
HOLIDAYS_2019 = pd.to_datetime(["2019-04-21", "2019-05-27", "2019-07-04"])  # Easter, Memorial Day, July 4


def calendar_clock(X):
    """Replace month and day of month, which never repeat in new data, with
    features that carry over: holiday distance, time of day, schedule padding."""
    out = pd.DataFrame(index=X.index)
    date = pd.to_datetime(
        pd.DataFrame({
            "year": 2019,
            "month": pd.to_numeric(X["month"], errors="coerce"),
            "day": pd.to_numeric(X["day_of_month"], errors="coerce"),
        }),
        errors="coerce",
    )
    gaps = np.column_stack([(date - h).dt.days.to_numpy(dtype=float) for h in HOLIDAYS_2019])
    gaps = np.where(np.abs(gaps) <= 5, gaps, np.nan)  # signed days from a holiday within 5 days
    near = pd.DataFrame(gaps, index=X.index).bfill(axis=1).iloc[:, 0]
    out["days_from_holiday"] = near
    out["near_holiday"] = near.notna().astype(float)

    def minutes(col):
        v = pd.to_numeric(X[col], errors="coerce").astype(float)
        return (v // 100) * 60 + v % 100

    dep, arr = minutes("sched_dep_hhmm"), minutes("sched_arr_hhmm")
    out["dep_minute"] = dep
    out["arr_minute"] = arr
    out["dep_since_4am"] = (dep - 240) % 1440  # the operating day starts around 4 am
    for name, v in (("dep", dep), ("arr", arr)):
        out[f"{name}_sin"] = np.sin(2 * np.pi * v / 1440)
        out[f"{name}_cos"] = np.cos(2 * np.pi * v / 1440)
    sched = pd.to_numeric(X["sched_minutes"], errors="coerce").astype(float)
    dist = pd.to_numeric(X["distance_miles"], errors="coerce").astype(float)
    out["tz_shift"] = (arr - dep - sched + 720) % 1440 - 720
    out["sched_speed"] = dist / sched.where(sched > 0)
    out["sched_padding"] = sched - (dist / 7.8 + 35)  # minutes above a typical block time
    dow = pd.to_numeric(X["day_of_week"], errors="coerce").astype(float)
    out["hour_of_week"] = (dow - 1) * 24 + dep / 60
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
        parts = [X.drop(columns=["id", "month", "day_of_month"]), calendar_clock(X), rot]
        airline = X.drop_duplicates("id").set_index("id")["airline"]
        for table, delay_col, airline_col, prefix in (
            ("origin_departures", "departure_delay_min", "dep_airline", "orig"),
            ("dest_arrivals", "arrival_delay_min", "arr_airline", "dest"),
        ):
            cond = airport_conditions(
                pd.unique(ids), airline, extra_tables[table], delay_col, airline_col, prefix
            ).loc[ids]
            cond.index = X.index
            parts.append(cond)
        return pd.concat(parts, axis=1)


# Two pipelines that compress long tails, two estimators each
PREPROCESS = [
    {"name": name, "categorical_name": categorical_name,
     "append_original": False, "differentiable": False,
     "global_transformer_name": None, "max_features_per_estimator": 2048,
     "max_onehot_cardinality": None, "random_sign_flip_numericals": True}
    for name, categorical_name in [
        ("squashing_scaler_default", "ordinal_shuffled"),
        ("quantile_norm", "ordinal"),
    ]
]

pipeline = Pipeline([
    ("features", FlightFeatures(extra_tables=extra_tables, join_keys=join_keys)),
    ("model", get_model("tabpfn", inference_config={"PREPROCESS_TRANSFORMS": PREPROCESS})),
])

if __name__ == "__main__":
    evaluate(
        pipeline,
        data_path="train.csv",
        target="target",
        task="classification",
        metric="roc_auc",
        experiment_name="tail_preprocess",
        description="Uses only the squashing scaler and quantile pipelines, two estimators each, because the delay "
                    "columns have long right tails",
        based_on="004_calendar_clock",
        single_fold=False,
        # The folds come from the data's `fold` column.
        timeout=1800,
    )
