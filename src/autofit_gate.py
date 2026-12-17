"""A gate for Autofit's approval mode: test each experiment locally before it takes TabPFN tokens.

Autofit started with --approval holds every experiment until it gets a yes or a no. For each one, the gate
rebuilds the experiment's columns from its train.py (no TabPFN call), fits XGBoost on them and on the columns of
the experiment it builds on, and compares the two on rows the Autofit fold does not score. It answers
`autofit approve` when the gain holds there and `autofit skip`, with the numbers, when it does not.

  autofit start data.csv --target y --approval ...
  autofit-python src/autofit_gate.py -s <session>                 # decide until the session ends
  autofit-python src/autofit_gate.py -s <session> --replay        # a finished session: decide, change nothing

Needs xgboost in Autofit's Python: uv pip install --python "$(which autofit-python)" xgboost
"""
import argparse, csv, glob, hashlib, json, os, re, runpy, subprocess, sys, time
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
import autofit.core as core
from autofit.core import unlabeled
from autofit.steering import evaluate_strings
import models

_seen = {}
core.evaluate = lambda pipeline, **kw: _seen.update(pipeline=pipeline)  # train.py hands over its pipeline, nothing is scored
core.get_model = lambda *a, **k: "passthrough"
BASE = "baseline"


def capture(train_py):
    """The feature steps of an experiment's train.py, unfitted. Runs the script with evaluate() and get_model() replaced."""
    _seen.clear()
    cwd = os.getcwd()
    os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(train_py)))))  # the session's work dir
    try:
        runpy.run_path(train_py, run_name="__main__")  # some scripts call evaluate() under an `if __name__` guard
    finally:
        os.chdir(cwd)
    return [step for _, step in getattr(_seen["pipeline"], "steps", [])[:-1]]


def build(steps, X, y, *others):
    """Fit the steps on X and return X and each of `others` transformed, as Autofit's cross-validation does."""
    out = [X.copy()] + [o.copy() for o in others]
    with unlabeled.providing(others[0].copy()):  # the rows to predict, no target
        for step in steps:  # by hand: sklearn refuses transform() on stateless steps
            out[0] = step.fit_transform(out[0], y.copy())
            out[1:] = [step.transform(o) for o in out[1:]]
    return [pd.DataFrame(o) for o in out]


def paired_gain(y, p, base, n=300, seed=0):
    """AUC(p) - AUC(base) on the same rows, and its 95% interval when the rows are resampled."""
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        d.append(roc_auc_score(y[i], p[i]) - roc_auc_score(y[i], base[i]))
    return roc_auc_score(y, p) - roc_auc_score(y, base), np.percentile(d, 2.5), np.percentile(d, 97.5)


class Gate:
    def __init__(self, session, check=None):
        self.work = os.path.join(os.path.abspath(os.path.expanduser(session if os.path.isdir(session) else f"~/.autofit/sessions/{session}")), "work")
        self.exps = glob.glob(f"{self.work}/experiments_*")[0]
        df = pd.read_csv(f"{self.work}/train.csv")
        y = df.pop("target")
        # Rows the Autofit fold scores are left out: the gate must not learn from the rows Autofit will judge on.
        fold = [c for c in df.columns if c.lower() == "fold"]
        if fold:
            free = (df[fold[0]] < 0).to_numpy()
            df = df.drop(columns=fold)
        else:
            free = np.ones(len(df), bool)
            free[np.load(f"{self.exps}/001_baseline/oof_indices.npy")] = False
        if not free.any():  # ponytail: full k-fold scores every row; then the gate only differs by split and model
            free[:] = True
            print("gate: every row is in an Autofit fold, so the gate splits all rows", flush=True)
        df, y = df[free].reset_index(drop=True), y[free].reset_index(drop=True)
        if check:  # e.g. "month == 11": check on the latest rows when rows are ordered in time
            ck = df.eval(check).to_numpy(bool)
        else:
            ck = np.zeros(len(df), bool)
            ck[train_test_split(np.arange(len(df)), test_size=0.25, stratify=y, random_state=0)[1]] = True
        self.Xa, self.ya, self.Xc = df[~ck], y[~ck], df[ck]
        # ponytail: binary target and AUC only; other tasks need their own metric and model objective
        pos = sorted(y.unique())[-1]
        self.ya01, self.yc01 = (self.ya == pos).astype(int).to_numpy(), (y[ck] == pos).astype(int).to_numpy()
        self.fit = lambda tr, parts: models.xgbes(tr, self.ya01, parts, verbose=False, folds=5)
        self.model = "xgb"
        self.scored, self.by_hash, self.decision = {}, {}, {}
        print(f"gate: {len(self.Xa)} rows to fit, {len(self.Xc)} rows to check", flush=True)

    def script(self, name):
        return f"{self.exps}/{name}/train.py"

    def parent(self, name, direct=False):
        """The experiment `name` builds on; one the gate skipped is passed over for its own parent."""
        based = evaluate_strings(open(self.script(name)).read(), ("based_on",))["based_on"] or BASE
        names = [os.path.basename(d) for d in sorted(glob.glob(f"{self.exps}/[0-9]*_*")) if os.path.basename(d) != name]
        hit = [n for n in names if based in (n, re.sub(r"^\d+_", "", n))]  # based_on comes with or without the number
        if not hit or hit[0].endswith("_" + BASE):
            return BASE
        return self.parent(hit[0]) if self.decision.get(hit[0]) == "skip" and not direct else hit[0]

    def score(self, name):
        """(hash of the columns, score per check row, number of columns) for an experiment, or for the raw columns."""
        if name not in self.scored:
            tr, ck = build([] if name == BASE else capture(self.script(name)), self.Xa, self.ya, self.Xc)
            tr, ck = models.align([tr, ck])
            h = hashlib.sha1(pd.util.hash_pandas_object(ck, index=False).to_numpy().tobytes()
                             + "|".join(map(str, ck.columns)).encode()).hexdigest()
            if h not in self.by_hash:
                self.by_hash[h] = self.fit(tr, [ck])[0]
            self.scored[name] = (h, self.by_hash[h], ck.shape[1])
        return self.scored[name]

    def judge(self, name):
        """Decide one experiment. Returns the log row; `decision` is approve or skip and `reason` says why."""
        t0 = time.time()
        row = dict(experiment=name, parent="", decision="approve", gain="", lo="", hi="", auc="", parent_auc="",
                   columns="", rows_check=len(self.Xc), model=self.model, same_as="", reason="")
        try:
            row["parent"] = par = self.parent(name)
            (h, p, n), (hb, pb, _) = self.score(name), self.score(par)
            row.update(columns=n, auc=round(roc_auc_score(self.yc01, p), 5), parent_auc=round(roc_auc_score(self.yc01, pb), 5))
            own = self.parent(name, direct=True)
            if own != par and h == self.score(own)[0]:  # settings changed on columns the gate already turned down
                row.update(decision="skip", same_as=own, reason=f"Same columns as {own}, which the gate skipped.")
            elif h == hb:
                row.update(same_as=par, reason=f"Not judged: same columns as {par}, only the model settings change.")
            else:
                g, lo, hi = paired_gain(self.yc01, p, pb)
                row.update(gain=round(g, 5), lo=round(lo, 5), hi=round(hi, 5))
                nums = f"{g:+.4f} AUC over {par} ({lo:+.4f} to {hi:+.4f}) with {self.model} on {len(self.Xc)} rows outside the fold"
                if lo > 0:
                    row["reason"] = f"Signal: {nums}."
                else:
                    row.update(decision="skip", reason=f"No gain a second model can see: {nums}. Not worth a TabPFN run.")
        except Exception as e:  # a gate that cannot judge must not block the session
            row["reason"] = f"Not judged: the gate failed on this script ({type(e).__name__}: {str(e)[:120]})."
        row["seconds"] = round(time.time() - t0, 1)
        self.decision[name] = row["decision"]
        print(f"gate: {row['decision'].upper():7s} {name}  {row['reason']}  [{row['seconds']}s]", flush=True)
        return row


def autofit(*args):
    r = subprocess.run(["autofit", *args, "--json"], capture_output=True, text=True)
    return json.loads(r.stdout) if r.stdout.strip().startswith("{") else {}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("-s", "--session", required=True, help="Autofit session id or directory")
    ap.add_argument("--check", help='pandas expression for the rows to check on, e.g. "month == 11" (default: a random 25%%)')
    ap.add_argument("--replay", action="store_true", help="decide every experiment of a finished session; sends nothing to Autofit")
    ap.add_argument("--patience", type=int, default=5, help="stop the session after this many skips in a row (skips do not count in Autofit's budget)")
    ap.add_argument("--log", help="CSV of the decisions (default: gate_<session>.csv)")
    a = ap.parse_args()
    gate = Gate(a.session, a.check)
    log = a.log or f"gate_{os.path.basename(a.session.rstrip('/'))}.csv"
    rows = []

    def decide(name, mode="live"):
        rows.append({**gate.judge(name), "mode": mode})
        with open(log, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
        return rows[-1]

    if a.replay:
        for d in sorted(glob.glob(f"{gate.exps}/[0-9]*_*/train.py")):
            name = os.path.basename(os.path.dirname(d))
            if not name.endswith("_" + BASE):
                decide(name, "replay")
        return
    # A session that already ran experiments: decide those first, so the gate knows which ones it would have skipped.
    for d in sorted(glob.glob(f"{gate.exps}/[0-9]*_*/result.json")):
        name = os.path.basename(os.path.dirname(d))
        if not name.endswith("_" + BASE):
            decide(name, "replay")
    in_a_row = 0
    while True:
        st = autofit("wait", "-s", a.session, "--every", "0", "--timeout", "600")
        if st.get("finished") or not st:
            break
        for p in st.get("pending") or []:
            row = decide(p["experiment"])
            autofit(row["decision"], "-s", a.session, "--experiment", p["experiment"],
                    *([row["reason"]] if row["decision"] == "skip" else []))
            in_a_row = in_a_row + 1 if row["decision"] == "skip" else 0
        if in_a_row >= a.patience:
            print(f"gate: {in_a_row} skips in a row, stopping the session", flush=True)
            autofit("stop", "-s", a.session)
            break
        time.sleep(2)


def demo():
    """Self-check: a column that carries the target gains with an interval above zero; a shuffled copy of it does not."""
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 4000)
    base = rng.normal(size=4000)
    g, lo, hi = paired_gain(y, base + y, base)
    assert lo > 0, (g, lo, hi)
    g, lo, hi = paired_gain(y, base + rng.permutation(y) * 0.01, base)
    assert lo <= 0 <= hi, (g, lo, hi)
    print("ok")


if __name__ == "__main__":
    demo() if sys.argv[1:] == ["--demo"] else main()
