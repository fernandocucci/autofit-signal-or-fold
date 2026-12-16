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
    """Aircraft history plus one trouble level per airport; one output row per input row."""

    SIDES = [
        ("origin", "origin_departures", "departure_delay_min", "dep_airline"),
        ("dest", "dest_arrivals", "arrival_delay_min", "arr_airline"),
    ]

    def fit(self, X, y=None):
        # The normal level of lateness, from the training rows' records only.
        self.normal_ = {}
        for side, table, delay, _ in self.SIDES:
            t = self.extra_tables[table]
            lateness = self.lateness(t.loc[t["id"].isin(X["id"]), delay])
            self.normal_[side] = float(np.nanmean(lateness)) if len(lateness) else 0.0
        self.learn_airline_habits(X)
        return super().fit(X, y)

    def learn_airline_habits(self, X):
        """Per airline: a quick ground stop, and flying time against the plan."""
        legs = self.extra_tables["previous_legs"].merge(
            X[["id", "airline", "origin"]], on="id", how="inner")
        one = legs[(legs["legs_back"] == 1) & (legs["leg_dest"] == legs["origin"])]
        ground = pd.Series(-one["leg_sched_arr_min"].to_numpy(dtype=float),
                           index=one["airline"].to_numpy(dtype=object))
        ground = ground[ground.between(20, 180)]
        extra = pd.Series(
            ((legs["leg_actual_arr_min"] - legs["leg_actual_dep_min"])
             - (legs["leg_sched_arr_min"] - legs["leg_sched_dep_min"])).to_numpy(dtype=float),
            index=legs["airline"].to_numpy(dtype=object)).dropna()
        self.ground_all_ = float(ground.quantile(0.1)) if len(ground) else float(MIN_TURN)
        self.extra_all_ = float(extra.median()) if len(extra) else 0.0
        # Airlines with fewer than 50 examples use the overall value.
        g, e = ground.groupby(level=0), extra.groupby(level=0)
        self.ground_ = g.quantile(0.1)[g.size() >= 50]
        self.extra_ = e.median()[e.size() >= 50]

    def add_forecast(self, out, legs):
        airline = out["airline"].to_numpy(dtype=object)
        ground = self.ground_.reindex(airline).fillna(self.ground_all_).to_numpy(dtype=float)
        extra = self.extra_.reindex(airline).fillna(self.extra_all_).to_numpy(dtype=float)
        legs = legs.drop_duplicates(["id", "legs_back"])
        ready = np.full(len(out), np.nan)
        for k in (3, 2, 1):
            t = legs[legs["legs_back"] == k].set_index("id").reindex(out["id"].to_numpy())
            sd, sa, ad, aa = (
                pd.to_numeric(t[c], errors="coerce").to_numpy(dtype=float)
                for c in ["leg_sched_dep_min", "leg_sched_arr_min",
                          "leg_actual_dep_min", "leg_actual_arr_min"])
            now = np.where(np.isfinite(sd), CUTOFF, np.nan)
            guess = np.where(np.isfinite(sd), np.fmax(np.fmax(sd, ready), now), np.nan)
            dep = np.where(np.isfinite(ad), ad, guess)
            arr = np.where(np.isfinite(aa), aa, np.fmax(dep + (sa - sd) + extra, now))
            ready = np.where(np.isfinite(arr), arr + ground, ready)
        # The plane sets the earliest departure; trouble at the origin can push it back.
        leave = np.fmax(np.fmax(ready, 0), out["origin_trouble_own_airline"].to_numpy())
        out["forecast_plane_ready"] = ready
        out["forecast_leaves_late"] = leave
        out["forecast_lands_late"] = leave + extra + out["dest_trouble"].to_numpy()

    @staticmethod
    def lateness(delay):
        """Minutes late: early counts as 0, and no flight counts for more than 2 hours."""
        return pd.to_numeric(delay, errors="coerce").clip(0, 120).to_numpy(dtype=float)

    def add_trouble(self, out, extra_tables):
        ids = out["id"].to_numpy()
        own = pd.Series(out["airline"].to_numpy(dtype=object), index=ids)
        for side, table, delay, line in self.SIDES:
            t = extra_tables[table]
            ago = pd.to_numeric(t["minutes_before_cutoff"], errors="coerce").to_numpy(dtype=float)
            d = pd.DataFrame({"id": t["id"].to_numpy(), "late": self.lateness(t[delay])})
            d["weight"] = 0.5 ** (ago / 45)  # a flight 45 minutes older counts half
            d["same"] = t[line].to_numpy(dtype=object) == d["id"].map(own).to_numpy(dtype=object)
            d = d.dropna(subset=["late", "weight"])
            d["weighted"] = d["late"] * d["weight"]
            whole = d.groupby("id")[["weighted", "weight"]].sum().reindex(ids).fillna(0)
            mine = d[d["same"]].groupby("id")[["weighted", "weight"]].sum().reindex(ids).fillna(0)
            # Few flights seen: stay close to normal (as if 3 ordinary flights were added).
            level = ((whole["weighted"] + 3 * self.normal_[side]) / (whole["weight"] + 3)).to_numpy()
            own_level = (mine["weighted"].to_numpy() + 3 * level) / (mine["weight"].to_numpy() + 3)
            out[f"{side}_trouble"] = level
            out[f"{side}_trouble_own_airline"] = own_level
            out[f"{side}_recent_flights"] = whole["weight"].to_numpy()

    def build_features(self, X, extra_tables):
        out = X.copy()
        self.add_legs(out, extra_tables["previous_legs"])
        self.add_trouble(out, extra_tables)
        self.add_forecast(out, extra_tables["previous_legs"])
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
             "max_onehot_cardinality": None, "random_sign_flip_numericals": False}
            for name, categorical_name in [
                ("none", "ordinal"),
                ("safepower", "ordinal_shuffled"),
                ("squashing_scaler_default", "ordinal_shuffled"),
                ("quantile_norm", "ordinal"),
            ]
        ]})),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target="target",
    task="classification",
    metric="roc_auc",
    experiment_name="realistic_forecast",
    description=(
        "Adds a forecast of how late this flight will leave and land. It learns how "
        "quickly each airline gets a plane ready again and how much time its flights "
        "usually make up in the air, then adds the trouble at both airports. This joins "
        "clues the model would otherwise have to combine by itself."
    ),
    based_on="010_no_mirrored_numbers",
    single_fold=False,
    # The folds come from the data's `fold` column.
    timeout=1800,
)
