"""Logistic regression that estimates the probability of a US recession
in the next 12 months.

Run from the project root to see the validation results:
    python -m src.model
"""

from dataclasses import dataclass

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from src.etl import PROCESSED_PATH, TARGET

# The Sahm rule is not a model input: it is 0.85 correlated with the 12-month
# unemployment change, and using both flips its coefficient to a negative,
# uninterpretable sign. The dashboard shows it as a context indicator instead.
FEATURES = {
    "spread_min_12m": "Yield curve (lowest 10y-3m spread, past 12 months)",
    "unrate_chg_12m": "Change in unemployment over 12 months",
}

# Traffic light thresholds on the 12-month recession probability
GREEN_BELOW = 0.20
RED_FROM = 0.50

# Out-of-sample test period: covers the 2001, 2008 and 2020 recessions
TEST_START = "2000-01-01"


@dataclass
class Validation:
    auc: float
    brier: float
    brier_baseline: float
    probabilities: pd.Series  # out-of-sample probabilities from TEST_START


def load_dataset() -> pd.DataFrame:
    return pd.read_csv(PROCESSED_PATH, index_col="date", parse_dates=True)


def _labelled(df: pd.DataFrame) -> pd.DataFrame:
    return df.dropna(subset=[TARGET])


def train(df: pd.DataFrame, end: str | None = None) -> Pipeline:
    """Fit the model on the labelled months before `end` (all of them if None)."""
    data = _labelled(df)
    if end is not None:
        data = data[data.index < end]
    model = make_pipeline(StandardScaler(), LogisticRegression())
    model.fit(data[list(FEATURES)], data[TARGET])
    return model


def predict(model: Pipeline, df: pd.DataFrame) -> pd.Series:
    """Probability of a recession in the next 12 months for every month."""
    proba = model.predict_proba(df[list(FEATURES)])[:, 1]
    return pd.Series(proba, index=df.index, name="probability")


def validate(df: pd.DataFrame, test_start: str = TEST_START) -> Validation:
    """Train before `test_start` and score the months after it."""
    model = train(df, end=test_start)
    test = _labelled(df)
    test = test[test.index >= test_start]
    proba = predict(model, test)
    base_rate = test[TARGET].mean()
    return Validation(
        auc=roc_auc_score(test[TARGET], proba),
        brier=brier_score_loss(test[TARGET], proba),
        brier_baseline=brier_score_loss(test[TARGET], [base_rate] * len(test)),
        probabilities=predict(model, df[df.index >= test_start]),
    )


def contributions(model: Pipeline, row: pd.Series) -> pd.Series:
    """Each feature's push on the log-odds for one month (coefficient x scaled value).

    Positive values raise the recession probability, negative values lower it.
    """
    scaler: StandardScaler = model.named_steps["standardscaler"]
    logit: LogisticRegression = model.named_steps["logisticregression"]
    x = row[list(FEATURES)].to_frame().T.astype(float)
    scaled = scaler.transform(x)[0]
    return pd.Series(logit.coef_[0] * scaled, index=list(FEATURES))


def traffic_light(probability: float) -> str:
    if probability < GREEN_BELOW:
        return "green"
    if probability < RED_FROM:
        return "amber"
    return "red"


if __name__ == "__main__":
    df = load_dataset()
    v = validate(df)
    print(f"Out-of-sample since {TEST_START[:4]}: AUC {v.auc:.3f}, "
          f"Brier {v.brier:.3f} (constant baseline {v.brier_baseline:.3f})")
    model = train(df)
    latest = df.iloc[-1]
    p = predict(model, df.tail(1)).iloc[0]
    print(f"Latest month {df.index[-1]:%Y-%m}: probability {p:.1%} -> {traffic_light(p)}")
    print("Contributions (log-odds):")
    print(contributions(model, latest).round(2).to_string())
