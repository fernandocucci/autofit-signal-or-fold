"""Career ratios + pay relative to peers."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from autofit.core import evaluate, get_model, unlabeled_rows


class CareerRatios(BaseEstimator, TransformerMixin):
    """Row-wise ratios between career columns (no fitting needed)."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        num = lambda c: pd.to_numeric(X[c], errors="coerce").astype(float)
        yac, tot = num("years_at_company"), num("total_working_years")
        X["tenure_share"] = yac / (tot + 1.0)
        X["promo_stall"] = num("years_since_promotion") / (yac + 1.0)
        X["years_per_employer"] = tot / (num("num_prior_companies") + 1.0)
        X["career_start_age"] = num("age") - tot
        X["income_per_level"] = num("monthly_income") / num("job_level").clip(lower=1)
        X["income_per_year_exp"] = num("monthly_income") / (tot + 1.0)
        return X


class PeerPay(BaseEstimator, TransformerMixin):
    """Pay compared with the median pay of the same role+level and the same role.

    Medians are learned in fit() from training rows plus the rows to predict
    (pay only, no target); unseen groups fall back to wider groups / overall.
    """

    def fit(self, X, y=None):
        rows = unlabeled_rows()
        both = X if rows is None else pd.concat([X, rows])
        inc = pd.to_numeric(both["monthly_income"], errors="coerce")
        role = both["job_role"].astype(str)
        lvl = pd.to_numeric(both["job_level"], errors="coerce")
        df = pd.DataFrame({"inc": inc, "role": role, "lvl": lvl})
        self.overall_ = float(inc.median())
        self.by_level_ = df.groupby("lvl")["inc"].median().to_dict()
        self.by_role_ = df.groupby("role")["inc"].median().to_dict()
        g = df.groupby(["role", "lvl"])["inc"].agg(["median", "size"])
        self.by_role_level_ = g.loc[g["size"] >= 20, "median"].to_dict()
        return self

    def transform(self, X):
        X = X.copy()
        inc = pd.to_numeric(X["monthly_income"], errors="coerce").astype(float)
        role = X["job_role"].astype(str).tolist()
        lvl = pd.to_numeric(X["job_level"], errors="coerce").tolist()
        lvl_med = np.array([self.by_level_.get(l, self.overall_) for l in lvl], dtype=float)
        role_med = np.array([self.by_role_.get(r, self.overall_) for r in role], dtype=float)
        rl_med = np.array([self.by_role_level_.get((r, l), lm) for r, l, lm in zip(role, lvl, lvl_med)], dtype=float)
        X["pay_vs_role_level"] = inc.values / rl_med
        X["pay_vs_level"] = inc.values / lvl_med
        X["pay_vs_role"] = inc.values / role_med
        return X


class ValueCounts(BaseEstimator, TransformerMixin):
    """How common each row's value is, per numeric column.

    Counts are learned in fit() from training rows plus the rows to predict
    (no target); a value never seen gets count 0.
    """

    COLS = ["age", "monthly_income", "salary_hike_pct", "years_at_company",
            "total_working_years", "years_since_promotion", "commute_minutes",
            "overtime_hours_per_week", "business_travel_days_per_year",
            "training_hours", "manager_support_score", "burnout_score",
            "engagement_score", "work_life_balance_score", "last_review_score",
            "perceived_ai_job_risk"]

    def fit(self, X, y=None):
        rows = unlabeled_rows()
        both = X if rows is None else pd.concat([X, rows])
        n = len(both)
        self.maps_ = {c: (pd.to_numeric(both[c], errors="coerce").round(4)
                          .value_counts() / n).to_dict() for c in self.COLS}
        return self

    def transform(self, X):
        X = X.copy()
        for c in self.COLS:
            v = pd.to_numeric(X[c], errors="coerce").round(4)
            m = self.maps_[c]
            X[f"freq_{c}"] = np.array([m.get(k, 0.0) for k in v.tolist()], dtype=float)
        return X


pipeline = Pipeline([
    ("ratios", CareerRatios()),
    ("peer_pay", PeerPay()),
    ("value_counts", ValueCounts()),
    ("model", get_model("tabpfn")),
])

evaluate(
    pipeline,
    data_path="train.csv",
    target="target",
    task="classification",
    metric="roc_auc",
    experiment_name="value_counts",
    description="Keeps the career and peer-pay measures and adds, for 16 number columns, how common each person's exact value is in the data. This data was produced by a generator that imitates a smaller real dataset, and how often a value appears can hint at how closely a row follows the real data. The counts never use the outcome.",
    based_on="005_peer_pay",
    single_fold=True,
    n_repeats=1,
    n_splits=8,
    timeout=1800,
)
