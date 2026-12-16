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


def week_of(X):
    """A number per calendar week of 2019, from month and day."""
    day = pd.to_datetime(pd.DataFrame({
        "year": 2019,
        "month": pd.to_numeric(X["month"], errors="coerce"),
        "day": pd.to_numeric(X["day_of_month"], errors="coerce"),
    }), errors="coerce")
    return ((day - pd.Timestamp("2019-01-01")).dt.days // 7).fillna(-1).to_numpy(dtype=int)


def joined(*cols):
    """One text key per row out of several columns."""
    key = pd.Series(cols[0]).reset_index(drop=True).astype(str)
    for c in cols[1:]:
        key = key + "|" + pd.Series(c).reset_index(drop=True).astype(str)
    return key.to_numpy(dtype=object)


class Habit:
    """Average of a value per key, pulled toward the overall average for rare keys."""

    def __init__(self, key, week, value, strength):
        d = pd.DataFrame({"key": key, "week": week, "value": value}).dropna()
        self.strength = strength
        self.overall = float(d["value"].mean()) if len(d) else 0.0
        self.total = d.groupby("key")["value"].agg(["sum", "count"])
        self.weekly = d.groupby(["key", "week"])["value"].agg(["sum", "count"])

    def look_up(self, key, week=None):
        got = self.total.reindex(key).fillna(0).to_numpy(dtype=float)
        if week is not None:  # training rows: leave their own week out
            own = self.weekly.reindex(pd.MultiIndex.from_arrays([key, week]))
            got = got - own.fillna(0).to_numpy(dtype=float)
        total, count = got[:, 0], got[:, 1]
        mean = (total + self.strength * self.overall) / (count + self.strength)
        return mean, count


class FlightFeatures(ExtraTablesTransformer):
    """Aircraft history plus habits of routes, airports and airlines learned in fit()."""

    def fit(self, X, y=None):
        self.leave_own_week_out_ = False
        self.learn_habits(X)
        return super().fit(X, y)

    def fit_transform(self, X, y=None, **kwargs):
        self.fit(X, y)
        self.leave_own_week_out_ = True
        try:
            return self.transform(X)
        finally:
            self.leave_own_week_out_ = False

    def learn_habits(self, X):
        info = pd.DataFrame({
            "id": X["id"].to_numpy(),
            "week": week_of(X),
            "airline": X["airline"].to_numpy(dtype=object),
            "origin": X["origin"].to_numpy(dtype=object),
            "dest": X["dest"].to_numpy(dtype=object),
        })
        # Only the records that belong to the training rows.
        dep = self.extra_tables["origin_departures"].merge(info, on="id", how="inner")
        arr = self.extra_tables["dest_arrivals"].merge(info, on="id", how="inner")
        legs = self.extra_tables["previous_legs"].merge(info, on="id", how="inner")
        self.habits_ = {}
        for name, t, place, delay, line in [
            ("leaving", dep, "origin", "departure_delay_min", "dep_airline"),
            ("landing", arr, "dest", "arrival_delay_min", "arr_airline"),
        ]:
            late = (t[delay] >= 15).astype(float)
            capped = t[delay].clip(-30, 180).astype(float)
            for what, value in [("share_late", late), ("mean_delay", capped)]:
                self.habits_[f"{name}_airport_{what}"] = Habit(t[place].to_numpy(), t["week"], value, 100)
                self.habits_[f"{name}_airline_{what}"] = Habit(t[line].to_numpy(), t["week"], value, 100)
                self.habits_[f"{name}_airport_airline_{what}"] = Habit(
                    joined(t[place], t[line]), t["week"], value, 100)
        took = legs["leg_actual_arr_min"] - legs["leg_actual_dep_min"]
        over = (took - (legs["leg_sched_arr_min"] - legs["leg_sched_dep_min"])).clip(-60, 120)
        route = joined(legs["leg_origin"], legs["leg_dest"])
        self.habits_["route_minutes"] = Habit(route, legs["week"], took, 0)
        self.habits_["route_overrun"] = Habit(route, legs["week"], over, 10)
        self.habits_["from_airport_overrun"] = Habit(legs["leg_origin"].to_numpy(), legs["week"], over, 30)
        self.habits_["to_airport_overrun"] = Habit(legs["leg_dest"].to_numpy(), legs["week"], over, 30)
        self.habits_["airline_overrun"] = Habit(legs["airline"].to_numpy(), legs["week"], over, 30)

    def add_habits(self, out):
        week = week_of(out) if self.leave_own_week_out_ else None
        airline, origin, dest = out["airline"], out["origin"], out["dest"]
        keys = {
            "leaving_airport": joined(origin), "leaving_airline": joined(airline),
            "leaving_airport_airline": joined(origin, airline),
            "landing_airport": joined(dest), "landing_airline": joined(airline),
            "landing_airport_airline": joined(dest, airline),
        }
        for name, key in keys.items():
            for what in ("share_late", "mean_delay"):
                out[f"usual_{name}_{what}"] = self.habits_[f"{name}_{what}"].look_up(key, week)[0]
        for name, key in [
            ("route_overrun", joined(origin, dest)), ("from_airport_overrun", joined(origin)),
            ("to_airport_overrun", joined(dest)), ("airline_overrun", joined(airline)),
        ]:
            out[f"usual_{name}"] = self.habits_[name].look_up(key, week)[0]
        with np.errstate(divide="ignore", invalid="ignore"):
            minutes, seen = self.habits_["route_minutes"].look_up(joined(origin, dest), week)
        minutes = np.where(seen > 0, minutes, np.nan)
        planned = pd.to_numeric(out["sched_minutes"], errors="coerce").to_numpy(dtype=float)
        miles = pd.to_numeric(out["distance_miles"], errors="coerce").to_numpy(dtype=float)
        out["route_times_seen"] = seen
        out["planned_minus_usual_minutes"] = planned - minutes
        # Planned time beyond flying at about 500 miles an hour.
        out["planned_slack"] = planned - miles / 500 * 60

    def build_features(self, X, extra_tables):
        out = X.copy()
        self.add_legs(out, extra_tables["previous_legs"])
        self.add_habits(out)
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
    ("model", get_model("tabpfn")),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target="target",
    task="classification",
    metric="roc_auc",
    experiment_name="track_record",
    description=(
        "Adds the usual behavior of each airport, airline and route, learned from past "
        "flights: how often they run late, and whether the timetable allows enough time "
        "for the trip. Some airports and routes are late more often than others, and a "
        "tight timetable leaves no room to catch up."
    ),
    based_on="002_aircraft_history",
    single_fold=False,
    # The folds come from the data's `fold` column.
    timeout=1800,
)
