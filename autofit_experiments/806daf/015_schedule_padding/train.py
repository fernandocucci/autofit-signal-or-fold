import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from autofit.core import ExtraTablesTransformer, evaluate, get_model, load_table

previous_legs = load_table("/Users/fernandocucci/.autofit/sessions/806daf/work/data/previous_legs.csv")
origin_departures = load_table("/Users/fernandocucci/.autofit/sessions/806daf/work/data/origin_departures.csv")
dest_arrivals = load_table("/Users/fernandocucci/.autofit/sessions/806daf/work/data/dest_arrivals.csv")
extra_tables = {"previous_legs": previous_legs, "origin_departures": origin_departures, "dest_arrivals": dest_arrivals}
join_keys = {"previous_legs": "id", "origin_departures": "id", "dest_arrivals": "id"}

CUTOFF = -120.0  # cutoff, in minutes relative to this flight's scheduled departure


def hhmm_to_min(s):
    s = pd.to_numeric(s, errors="coerce")
    return (s // 100) * 60 + (s % 100)



def airport_stats(tbl, delay_col, airline_col, X, prefix):
    t = tbl.copy()
    t["delay"] = pd.to_numeric(t[delay_col], errors="coerce")
    t["mbc"] = pd.to_numeric(t["minutes_before_cutoff"], errors="coerce")
    t["late15"] = (t["delay"] >= 15).astype(float)
    t["late60"] = (t["delay"] >= 60).astype(float)
    t["pos_delay"] = t["delay"].clip(lower=0)
    out = pd.DataFrame(index=pd.Index(X["id"].unique(), name="id"))

    def agg(sub, tag):
        g = sub.groupby("id")
        r = pd.DataFrame({
            f"{prefix}_{tag}_n": g.size(),
            f"{prefix}_{tag}_mean": g["delay"].mean(),
            f"{prefix}_{tag}_median": g["delay"].median(),
            f"{prefix}_{tag}_p90": g["delay"].quantile(0.9),
            f"{prefix}_{tag}_max": g["delay"].max(),
            f"{prefix}_{tag}_posmean": g["pos_delay"].mean(),
            f"{prefix}_{tag}_late15": g["late15"].mean(),
            f"{prefix}_{tag}_late60": g["late60"].mean(),
        })
        return r

    out = out.join(agg(t, "all"))
    out = out.join(agg(t[t["mbc"] <= 30], "last30"))
    t["late30"] = (t["delay"] >= 30).astype(float)
    g15 = t[t["mbc"] <= 15].groupby("id")
    gr = t[t["mbc"] <= 60].groupby("id")
    ge = t[t["mbc"] > 60].groupby("id")
    out[f"{prefix}_last15_n"] = g15.size()
    out[f"{prefix}_last15_mean"] = g15["delay"].mean()
    out[f"{prefix}_last15_late15"] = g15["late15"].mean()
    out[f"{prefix}_all_late30"] = t.groupby("id")["late30"].mean()
    out[f"{prefix}_trend_mean"] = gr["delay"].mean() - ge["delay"].mean()
    out[f"{prefix}_trend_late15"] = gr["late15"].mean() - ge["late15"].mean()
    out[f"{prefix}_trend_n"] = gr.size().reindex(out.index).fillna(0) - ge.size().reindex(out.index).fillna(0)
    # recency-weighted mean delay (half-life 30 minutes)
    w = np.power(0.5, t["mbc"] / 30.0)
    t["wd"] = w * t["delay"]
    t["w"] = w.where(t["delay"].notna(), 0.0)
    gw = t.groupby("id")
    out[f"{prefix}_recent_wmean"] = gw["wd"].sum() / gw["w"].sum().replace(0, np.nan)
    # same airline as the flight
    al = X.set_index("id")["airline"].astype(str)
    t["own_airline"] = t["id"].map(al)
    same = t[t[airline_col].astype(str) == t["own_airline"]]
    out = out.join(agg(same, "same_al"))
    n_cols = [c for c in out.columns if c.endswith("_n")]
    out[n_cols] = out[n_cols].fillna(0)
    return out


class PrevLegFeatures(ExtraTablesTransformer):
    def build_features(self, X, extra_tables):
        X = X.copy()
        X["dep_min_of_day"] = hhmm_to_min(X["sched_dep_hhmm"])
        X["arr_min_of_day"] = hhmm_to_min(X["sched_arr_hhmm"])

        p = extra_tables["previous_legs"].copy()
        for c in ["legs_back", "leg_sched_dep_min", "leg_sched_arr_min", "leg_actual_dep_min", "leg_actual_arr_min"]:
            p[c] = pd.to_numeric(p[c], errors="coerce")
        sd, sa, ad, aa = p["leg_sched_dep_min"], p["leg_sched_arr_min"], p["leg_actual_dep_min"], p["leg_actual_arr_min"]
        block = sa - sd
        p["dep_delay"] = ad - sd
        p["arr_delay"] = aa - sa
        p["dep_known"] = ad.notna().astype(float)
        p["arr_known"] = aa.notna().astype(float)
        # Departure delay known lower bound: not departed by cutoff although scheduled before it
        not_dep = ad.isna()
        p["dep_delay_lb"] = np.where(not_dep, np.maximum(0.0, CUTOFF - sd), p["dep_delay"])
        # Projected arrival (relative to our scheduled departure)
        dep_est = np.where(not_dep, np.maximum(sd, CUTOFF), ad)
        p["proj_arr"] = np.where(aa.notna(), aa, dep_est + block)
        p["proj_arr_delay"] = p["proj_arr"] - sa

        wide = {}
        cols = ["leg_sched_dep_min", "leg_sched_arr_min", "dep_delay", "arr_delay", "dep_known", "arr_known",
                "dep_delay_lb", "proj_arr", "proj_arr_delay"]
        for k in (1, 2, 3):
            sub = p[p["legs_back"] == k].drop_duplicates("id").set_index("id")
            for c in cols:
                wide[f"leg{k}_{c}"] = sub[c]
            if k == 1:
                wide["leg1_origin"] = sub["leg_origin"]
                wide["leg1_dest"] = sub["leg_dest"]
        wide = pd.DataFrame(wide)
        g = p.groupby("id")
        wide["n_prev_legs"] = g.size()
        wide["max_dep_delay_lb"] = g["dep_delay_lb"].max()
        wide["max_arr_delay"] = g["arr_delay"].max()
        wide["mean_dep_delay"] = g["dep_delay"].mean()

        # Walk the aircraft's chain oldest -> newest, propagating delays and respecting the cutoff
        prev_arr = np.full(len(wide), -np.inf)
        for k in (3, 2, 1):
            sdk = wide[f"leg{k}_leg_sched_dep_min"].to_numpy(dtype=float)
            sak = wide[f"leg{k}_leg_sched_arr_min"].to_numpy(dtype=float)
            dk = wide[f"leg{k}_dep_delay"].to_numpy(dtype=float) + sdk
            ak = wide[f"leg{k}_arr_delay"].to_numpy(dtype=float) + sak
            has = ~np.isnan(sdk)
            dep = np.where(~np.isnan(dk), dk, np.maximum.reduce([sdk, np.full_like(sdk, CUTOFF), prev_arr + 30.0]))
            arr = np.where(~np.isnan(ak), ak, np.maximum(dep + (sak - sdk), CUTOFF))
            wide[f"leg{k}_chain_arr"] = np.where(has, arr, np.nan)
            wide[f"leg{k}_chain_arr_delay"] = np.where(has, arr - sak, np.nan)
            wide[f"leg{k}_arr_delay_lb"] = np.where(has & np.isnan(ak), np.maximum(0.0, CUTOFF - sak), wide[f"leg{k}_arr_delay"])
            prev_arr = np.where(has, arr, prev_arr)
        wide["chain_ready_time"] = np.where(np.isfinite(prev_arr), prev_arr + 30.0, np.nan)
        wide["chain_est_dep_delay"] = np.maximum(0.0, wide["chain_ready_time"])
        wide["chain_est_dep_delay_turn45"] = np.maximum(0.0, np.where(np.isfinite(prev_arr), prev_arr + 45.0, np.nan))
        X = X.merge(wide, left_on="id", right_index=True, how="left")
        X["n_prev_legs"] = X["n_prev_legs"].fillna(0)
        X["leg1_connects"] = (X["leg1_dest"].astype(str) == X["origin"].astype(str)).astype(float)
        X.loc[X["leg1_dest"].isna(), "leg1_connects"] = np.nan
        # Slack: minutes between projected inbound arrival and our scheduled departure
        X["leg1_proj_slack"] = -X["leg1_proj_arr"]
        X["leg1_sched_slack"] = -X["leg1_leg_sched_arr_min"]
        X["leg1_proj_late_vs_turn40"] = X["leg1_proj_arr"] + 40.0
        od = airport_stats(extra_tables["origin_departures"], "departure_delay_min", "dep_airline", X, "orig")
        da = airport_stats(extra_tables["dest_arrivals"], "arrival_delay_min", "arr_airline", X, "dest")
        X = X.merge(od, left_on="id", right_index=True, how="left")
        X = X.merge(da, left_on="id", right_index=True, how="left")
        # Calendar: days to the nearest major travel holiday (2019 calendar) instead of raw month/day
        date = pd.to_datetime(dict(year=2019, month=pd.to_numeric(X["month"], errors="coerce"),
                                   day=pd.to_numeric(X["day_of_month"], errors="coerce")), errors="coerce")
        hol = pd.to_datetime(["2019-09-02", "2019-10-14", "2019-11-11", "2019-11-28", "2019-12-25", "2020-01-01"])
        diffs = np.stack([(date - h).dt.days.to_numpy(dtype=float) for h in hol], axis=1)
        idx = np.nanargmin(np.where(np.isnan(diffs), np.inf, np.abs(diffs)), axis=1)
        X["days_from_holiday"] = diffs[np.arange(len(X)), idx]
        X["abs_days_from_holiday"] = np.abs(X["days_from_holiday"])
        X["big_holiday_window"] = np.nanmin(np.abs(diffs[:, 3:]), axis=1)  # Thanksgiving / Christmas / New Year
        X = X.drop(columns=["leg1_origin", "leg1_dest", "id", "month", "day_of_month"])
        return X


from sklearn.base import BaseEstimator, TransformerMixin


class TypicalAirportLevels(BaseEstimator, TransformerMixin):
    """Learns in fit() each airport's usual traffic and delay for an hour of day; adds today's gap to it."""

    SPECS = [  # (airport column, hour column, feature, smoothing)
        ("origin", "dep_hour", "orig_all_n"),
        ("origin", "dep_hour", "orig_all_mean"),
        ("origin", "dep_hour", "orig_all_late15"),
        ("dest", "arr_hour", "dest_all_n"),
        ("dest", "arr_hour", "dest_all_mean"),
        ("dest", "arr_hour", "dest_all_late15"),
    ]

    def _hours(self, X):
        X = X.copy()
        X["dep_hour"] = (pd.to_numeric(X["dep_min_of_day"], errors="coerce") // 60).fillna(-1).astype(int)
        X["arr_hour"] = (pd.to_numeric(X["arr_min_of_day"], errors="coerce") // 60).fillna(-1).astype(int)
        return X

    def fit(self, X, y=None):
        X = self._hours(X)
        self.maps_ = {}
        for ap, hr, f in self.SPECS:
            v = pd.to_numeric(X[f], errors="coerce")
            glob = v.mean()
            by_ap = v.groupby(X[ap].astype(str)).agg(["mean", "count"])
            by_aph = v.groupby([X[ap].astype(str), X[hr]]).agg(["mean", "count"])
            k = 5.0
            # shrink airport-hour toward airport, airport toward global
            ap_s = (by_ap["mean"] * by_ap["count"] + glob * k) / (by_ap["count"] + k)
            self.maps_[f] = (glob, ap_s.to_dict(), by_aph, k)
        return self

    def transform(self, X):
        X = self._hours(X)
        out = X.copy()
        for ap, hr, f in self.SPECS:
            glob, ap_map, by_aph, k = self.maps_[f]
            a = X[ap].astype(str)
            ap_mean = a.map(ap_map).astype(float).fillna(glob)
            idx = pd.MultiIndex.from_arrays([a, X[hr]])
            m = by_aph["mean"].reindex(idx).to_numpy()
            c = by_aph["count"].reindex(idx).fillna(0).to_numpy()
            m = np.where(np.isnan(m), 0.0, m)
            typical = (m * c + ap_mean.to_numpy() * k) / (c + k)
            out[f + "_typical"] = typical
            v = pd.to_numeric(X[f], errors="coerce")
            out[f + "_vs_typical"] = v - typical
            if f.endswith("_n"):
                out[f + "_ratio_typical"] = v / np.maximum(typical, 0.5)
        return out.drop(columns=["dep_hour", "arr_hour"])


class SchedulePadding(BaseEstimator, TransformerMixin):
    """Learns in fit() the usual scheduled flight time per route (and per distance band) from training flights;
    adds how much extra time this flight's schedule has."""

    def fit(self, X, y=None):
        sm = pd.to_numeric(X["sched_minutes"], errors="coerce")
        route = X["route"].fillna("NA").astype(str)
        band = (pd.to_numeric(X["distance_miles"], errors="coerce") // 100).fillna(-1).astype(int)
        self.route_med_ = sm.groupby(route).median().to_dict()
        self.band_med_ = sm.groupby(band).median().to_dict()
        self.global_med_ = float(sm.median())
        return self

    def transform(self, X):
        out = X.copy()
        sm = pd.to_numeric(X["sched_minutes"], errors="coerce")
        dist = pd.to_numeric(X["distance_miles"], errors="coerce")
        route = X["route"].fillna("NA").astype(str)
        band = (dist // 100).fillna(-1).astype(int)
        band_med = band.map(self.band_med_).astype(float).fillna(self.global_med_)
        route_med = route.map(self.route_med_).astype(float).fillna(band_med)
        out["sched_min_per_mile"] = sm / dist.where(dist > 0)
        out["sched_vs_route_usual"] = sm - route_med
        out["sched_vs_distance_usual"] = sm - band_med
        return out


pipeline = Pipeline([
    ("features", PrevLegFeatures(extra_tables=extra_tables, join_keys=join_keys)),
    ("typical", TypicalAirportLevels()),
    ("padding", SchedulePadding()),
    ("model", get_model("tabpfn", inference_config={"OUTLIER_REMOVAL_STD": None})),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target="target",
    task="classification",
    metric="roc_auc",
    experiment_name="schedule_padding",
    description=(
        "Builds on the best run. Airlines sometimes give a flight extra scheduled time, which lets a plane that "
        "leaves late still arrive on time. This adds scheduled minutes per mile, and how much longer this "
        "flight's schedule is than what is usual for the same route (learned from the training flights), "
        "so the model can tell how much delay the schedule can absorb."
    ),
    based_on="014_no_outlier_clip",
    single_fold=False,
    timeout=1800,
)
