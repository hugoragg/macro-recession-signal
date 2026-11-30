"""Model that estimates the probability of a US recession in the next 12 months.

An equal-weight ensemble of a regularized logistic regression (smooth, easy to
read) and a random forest (captures non-linear effects and interactions), on six
indicators from five parts of the economy.

Run from the project root to compute and save the walk-forward validation:
    python -m src.model
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.etl import HORIZON_MONTHS, MODEL_FEATURES, PROCESSED_PATH, ROOT, TARGET

# Why these six (each scored on its own in walk-forward tests, then combined):
# - Yield curve: the classic leading signal (Estrella & Mishkin; New York Fed model)
# - Credit spread change: widening corporate spreads signal stress (Gilchrist & Zakrajsek)
# - Financial conditions (NFCI): broad stress in funding, credit and equity markets
# - Initial claims: the fastest labor-market data, weekly
# - Manufacturing hours: firms cut hours before they cut jobs
# - Building permits: housing turns early in the cycle
# Tested and left out (no gain out of sample, or collinear with the six above):
# unemployment change, Sahm rule, payrolls, Fed funds changes, industrial
# production, oil prices, real income and interaction terms.
FEATURES = {
    "spread_min_12m": "Yield curve (lowest 10y-3m spread, 12m)",
    "credit_chg_6m": "Credit spread, 6-month change",
    "nfci": "Financial conditions (NFCI)",
    "claims_yoy": "Initial jobless claims, year on year",
    "hours_chg_12m": "Manufacturing weekly hours, 12m change",
    "permit_yoy": "Building permits, year on year",
}
assert list(FEATURES) == MODEL_FEATURES

SHORT_LABELS = {
    "spread_min_12m": "Yield curve",
    "credit_chg_6m": "Credit spreads",
    "nfci": "Financial conditions",
    "claims_yoy": "Jobless claims",
    "hours_chg_12m": "Factory hours",
    "permit_yoy": "Building permits",
}

# Traffic light thresholds on the 12-month recession probability.
# The base rate is about 16%; above 35% the model has flagged every recession
# since 1985 ahead of time (see the walk-forward validation).
GREEN_BELOW = 0.20
RED_FROM = 0.35

# Walk-forward validation: retrain every January from this year on
TEST_START_YEAR = 1985
VALIDATION_PATH = ROOT / "data" / "processed" / "validation.csv"


class RecessionModel:
    """Average of a regularized logistic regression and a random forest."""

    def __init__(self, n_jobs: int = -1):
        self.logit = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
        self.forest = RandomForestClassifier(
            n_estimators=400, min_samples_leaf=20, random_state=0, n_jobs=n_jobs
        )

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "RecessionModel":
        X = X[MODEL_FEATURES]
        self.logit.fit(X, y)
        self.forest.fit(X, y)
        self.medians_ = X.median()
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        X = X[MODEL_FEATURES]
        p = (self.logit.predict_proba(X)[:, 1] + self.forest.predict_proba(X)[:, 1]) / 2
        return p


@dataclass
class Validation:
    auc: float
    brier: float
    brier_baseline: float
    log_loss: float
    probabilities: pd.Series  # walk-forward (real-time style) probabilities


def load_dataset() -> pd.DataFrame:
    return pd.read_csv(PROCESSED_PATH, index_col="date", parse_dates=True)


def _complete(df: pd.DataFrame) -> pd.DataFrame:
    """Months where every model input is available (from 1971, when NFCI starts)."""
    return df.dropna(subset=MODEL_FEATURES)


def train(df: pd.DataFrame, end: pd.Timestamp | str | None = None) -> RecessionModel:
    """Fit on the months whose 12-month outcome was already known at `end`."""
    data = _complete(df).dropna(subset=[TARGET])
    if end is not None:
        data = data[data.index < pd.Timestamp(end) - pd.DateOffset(months=HORIZON_MONTHS)]
    return RecessionModel().fit(data[MODEL_FEATURES], data[TARGET])


def predict(model: RecessionModel, df: pd.DataFrame) -> pd.Series:
    """Probability of a recession in the next 12 months, for every complete month."""
    data = _complete(df)
    return pd.Series(model.predict_proba(data), index=data.index, name="probability")


def walk_forward(df: pd.DataFrame, start_year: int = TEST_START_YEAR) -> pd.Series:
    """Retrain every January using only data known then; predict that year's months."""
    data = _complete(df)
    out = []
    for year in range(start_year, data.index.max().year + 1):
        start = pd.Timestamp(f"{year}-01-01")
        test = data[(data.index >= start) & (data.index < start + pd.DateOffset(years=1))]
        if test.empty:
            continue
        out.append(predict(train(df, end=start), test))
    return pd.concat(out).rename("walk_forward")


def score(df: pd.DataFrame, probabilities: pd.Series) -> Validation:
    y = df.loc[probabilities.index, TARGET]
    known = y.notna()
    y, p = y[known], probabilities[known]
    base_rate = y.mean()
    return Validation(
        auc=roc_auc_score(y, p),
        brier=brier_score_loss(y, p),
        brier_baseline=base_rate * (1 - base_rate),
        log_loss=log_loss(y, p.clip(1e-4, 1 - 1e-4)),
        probabilities=probabilities,
    )


def validate(df: pd.DataFrame, use_saved: bool = True) -> Validation:
    """Walk-forward validation; loads the saved run if available (it takes a minute)."""
    if use_saved and VALIDATION_PATH.exists():
        saved = pd.read_csv(VALIDATION_PATH, index_col="date", parse_dates=True)["walk_forward"]
        return score(df, saved)
    probabilities = walk_forward(df)
    VALIDATION_PATH.parent.mkdir(parents=True, exist_ok=True)
    probabilities.to_csv(VALIDATION_PATH, index_label="date")
    return score(df, probabilities)


def contributions(model: RecessionModel, row: pd.Series) -> pd.Series:
    """How much each input moves today's probability, in probability points.

    For each input, compares the prediction with the same month where that one
    input is set to its historical median. Positive values raise the risk.
    """
    base = row[MODEL_FEATURES].to_frame().T.astype(float)
    p = model.predict_proba(base)[0]
    out = {}
    for feature in MODEL_FEATURES:
        neutral = base.copy()
        neutral[feature] = model.medians_[feature]
        out[feature] = p - model.predict_proba(neutral)[0]
    return pd.Series(out)


def traffic_light(probability: float) -> str:
    if probability < GREEN_BELOW:
        return "green"
    if probability < RED_FROM:
        return "amber"
    return "red"


def episodes(probabilities: pd.Series, usrec: pd.Series) -> pd.DataFrame:
    """Peak walk-forward probability in the 18 months before each recession since 1985."""
    flag = usrec.fillna(0).astype(int)
    starts = flag.index[(flag == 1) & (flag.shift(1, fill_value=0) == 0)]
    rows = []
    for start in starts[starts.year >= probabilities.index.min().year + 1]:
        window = probabilities[(probabilities.index < start)
                               & (probabilities.index >= start - pd.DateOffset(months=18))]
        red = window[window >= RED_FROM]
        rows.append({"recession": start, "peak": window.max(),
                     "first_red": red.index.min() if len(red) else pd.NaT})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = load_dataset()
    v = validate(df, use_saved=False)
    print(f"Walk-forward since {TEST_START_YEAR}: AUC {v.auc:.3f}, Brier {v.brier:.3f} "
          f"(constant baseline {v.brier_baseline:.3f}), log loss {v.log_loss:.3f}")
    print(episodes(v.probabilities, df["USREC"]).to_string(index=False))
    p = v.probabilities
    print(f"2022-2024 average {p['2022':'2024'].mean():.0%}, quiet 2013-2018 average {p['2013':'2018'].mean():.0%}")
    model = train(df)
    latest = _complete(df).iloc[-1]
    prob = model.predict_proba(latest.to_frame().T)[0]
    print(f"Latest month {latest.name:%Y-%m}: probability {prob:.1%} -> {traffic_light(prob)}")
    print("Contributions (probability points):")
    print((contributions(model, latest) * 100).round(1).to_string())
