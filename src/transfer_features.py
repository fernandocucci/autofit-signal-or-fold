"""Stage 1: rebuild the columns each Autofit experiment made, without TabPFN.

Takes each experiment's feature steps from its own train.py (autofit_gate.capture),
fits them on the session's training rows, and saves the transformed
training rows, validation fold and held-out rows. Run with autofit-python.
Usage: autofit-python src/transfer_features.py attrition | flights | flights_q2
"""
import glob, os, sys
import numpy as np, pandas as pd
import autofit.core as core
from autofit_gate import build, capture  # the same capture of train.py the gate uses

case = sys.argv[1]
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SESS = os.path.expanduser("~/.autofit/sessions")
OUT = f"{ROOT}/transfer/{case}/frames"
os.makedirs(OUT, exist_ok=True)
# Only experiments that add columns; an experiment that changes TabPFN settings cannot move to another model.
EXPS = {
    "attrition": {"edfc58": ["004_career_ratios", "005_peer_pay", "006_strain_scores", "007_value_counts", "008_reward_gap"],
                  "676493": ["004_user_logreg_score", "005_user_pairwise_products", "006_original_value_rates", "007_ordered_education_workmode"]},
    "flights": {"806daf": ["004_prev_legs", "005_airport_delays", "006_traffic_anomaly", "007_late_rates", "008_turnaround",
                           "010_holiday_distance", "011_chain_propagation", "012_airport_trend", "013_airline_airport_typical", "015_schedule_padding"],
                # the live session with the gate on: what it approved and what it skipped
                "94f9be": ["002_aircraft_history", "003_airport_conditions", "004_track_record", "005_holiday_calendar",
                           "008_airport_trouble_level", "009_growing_trouble", "011_realistic_forecast", "012_widespread_or_few",
                           "013_own_airline_day", "014_unusual_day", "016_how_late"]},
    # a new period (April to June 2019), decided by the corrected gate: what it keeps and the best one it skipped
    "flights_q2": {"03a117": ["004_calendar_clock", "006_rotation_context"]},
}[case]
first = next(iter(EXPS))
work = f"{SESS}/{first}/work"
df = pd.read_csv(f"{work}/train.csv")
val_idx = np.load(glob.glob(f"{work}/experiments_*/001_baseline/oof_indices.npy")[0])
mask = np.zeros(len(df), bool); mask[val_idx] = True
y = df.pop("target")
df = df.drop(columns=[c for c in df.columns if c.lower() == "fold"])
extra = {}  # other frames to save as pseudo-experiments (hand-made reference features)
if case == "attrition":
    hold = pd.read_csv(f"{ROOT}/data/holdout_100k.csv"); y_hold = hold.pop("attrition"); hold = hold[df.columns]
    Xtr, ytr, Xva = df[~mask], y[~mask], df[mask]
    pos = "Yes"
else:
    F = f"{ROOT}/data_{case}"  # data_flights, data_flights_q2
    hold = pd.read_csv(f"{F}/holdout_flights.csv"); y_hold = hold.pop("late15"); hold = hold[df.columns]
    Xtr, ytr, Xva = df[~mask], y[~mask], df[mask]  # the fold column: October-November train, December validates
    pos = 1
    hm = pd.concat([pd.read_csv(f"{F}/handmade.csv"), pd.read_csv(f"{F}/holdout_handmade.csv")])
    extra["handmade_door1"] = [x.merge(hm, on="id", how="left") for x in (Xtr, Xva, hold)]
    # The session's lookup tables hold the session's flights only. Add the held-out flights' rows:
    # a keyed table reaches each step cut down to the ids it transforms, so this changes nothing for the session's rows.
    load = core.load_table
    core.load_table = lambda path: pd.concat([load(path), load(f"{F}/holdout_{os.path.basename(path)}")], ignore_index=True)

def save(name, tr, va, ho):
    for part, f in [("train", tr), ("val", va), ("hold", ho)]:
        pd.DataFrame(f).to_parquet(f"{OUT}/{name}__{part}.parquet")
    print(name, tr.shape, sorted(set(tr.columns) - set(df.columns))[:6], flush=True)


save("baseline", Xtr, Xva, hold)
for name, parts in extra.items():
    save(name, *parts)
for part, v in [("train", ytr), ("val", y[mask]), ("hold", y_hold)]:
    pd.DataFrame({"y": (v == pos).astype(int).to_numpy()}).to_parquet(f"{OUT}/y_{part}.parquet")

for s, names in EXPS.items():
    for n in names:
        steps = capture(glob.glob(f"{SESS}/{s}/work/experiments_*/{n}/train.py")[0])
        save(f"{s}_{n}", *build(steps, Xtr, ytr, Xva, hold))
