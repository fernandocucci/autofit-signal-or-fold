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

# 2019 calendar: Thanksgiving, Christmas, New Year.
BIG_HOLIDAYS = ["2019-11-28", "2019-12-25", "2020-01-01"]
# Columbus Day and Veterans Day.
LONG_WEEKENDS = ["2019-10-14", "2019-11-11"]


class FlightFeatures(ExtraTablesTransformer):
    """Aircraft history plus holiday distance; one output row per input row."""

    def build_features(self, X, extra_tables):
        out = X.copy()
        self.add_legs(out, extra_tables["previous_legs"])
        self.add_calendar(out)
        return out.drop(columns=["id", "month", "day_of_month"])

    def add_calendar(self, out):
        """Holiday distance and clock times instead of the raw date."""
        date = pd.to_datetime(pd.DataFrame({
            "year": 2019,
            "month": pd.to_numeric(out["month"], errors="coerce"),
            "day": pd.to_numeric(out["day_of_month"], errors="coerce"),
        }), errors="coerce")
        # Days after (+) or before (-) the nearest big travel holiday; a week or more
        # away counts as an ordinary day.
        away = np.column_stack([
            (date - pd.Timestamp(h)).dt.days.to_numpy(dtype=float) for h in BIG_HOLIDAYS
        ])
        away = np.where(np.isnan(away), 99.0, away)
        nearest = away[np.arange(len(away)), np.abs(away).argmin(axis=1)]
        out["days_from_holiday"] = np.clip(nearest, -7, 7)
        out["days_to_or_from_holiday"] = np.minimum(np.abs(nearest), 7)
        out["long_weekend"] = np.column_stack([
            (date - pd.Timestamp(h)).dt.days.between(-3, 1).to_numpy() for h in LONG_WEEKENDS
        ]).any(axis=1).astype(float)
        for side in ("dep", "arr"):
            hhmm = pd.to_numeric(out[f"sched_{side}_hhmm"], errors="coerce")
            minutes = (hhmm // 100) * 60 + hhmm % 100
            out[f"{side}_minute_of_day"] = minutes
            out[f"{side}_clock_sin"] = np.sin(2 * np.pi * minutes / 1440)
            out[f"{side}_clock_cos"] = np.cos(2 * np.pi * minutes / 1440)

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
    ("model", get_model("tabpfn")),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target="target",
    task="classification",
    metric="roc_auc",
    experiment_name="holiday_calendar",
    description=(
        "Replaces the month and day with how many days the flight is from Thanksgiving, "
        "Christmas or New Year 2019, and writes times as minutes of the day. The model "
        "learns from October and November, so a December date is new to it, but being "
        "close to a holiday is something it has already seen."
    ),
    based_on="002_aircraft_history",
    single_fold=False,
    # The folds come from the data's `fold` column.
    timeout=1800,
)
