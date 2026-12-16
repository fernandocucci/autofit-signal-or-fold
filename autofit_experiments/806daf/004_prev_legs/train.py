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

        X = X.merge(wide, left_on="id", right_index=True, how="left")
        X["n_prev_legs"] = X["n_prev_legs"].fillna(0)
        X["leg1_connects"] = (X["leg1_dest"].astype(str) == X["origin"].astype(str)).astype(float)
        X.loc[X["leg1_dest"].isna(), "leg1_connects"] = np.nan
        # Slack: minutes between projected inbound arrival and our scheduled departure
        X["leg1_proj_slack"] = -X["leg1_proj_arr"]
        X["leg1_sched_slack"] = -X["leg1_leg_sched_arr_min"]
        X["leg1_proj_late_vs_turn40"] = X["leg1_proj_arr"] + 40.0
        X = X.drop(columns=["leg1_origin", "leg1_dest", "id"])
        return X


pipeline = Pipeline([
    ("features", PrevLegFeatures(extra_tables=extra_tables, join_keys=join_keys)),
    ("model", get_model("tabpfn")),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target="target",
    task="classification",
    metric="roc_auc",
    experiment_name="prev_legs",
    description=(
        "Adds what we know about the same airplane's earlier flights that day: how late they left and landed, "
        "whether the plane that will fly us has taken off yet, and an estimate of how many minutes of spare time "
        "it will have on the ground before our flight. A late incoming plane is a main cause of late flights. "
        "Also turns the clock times (like 1430) into minutes since midnight."
    ),
    based_on="baseline",
    single_fold=False,
    timeout=1800,
)
