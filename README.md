# Recession Traffic Light

Author: Hugo Raggini Paternain · DAVD 2026–2027 · ICAI

**Live app:** https://recession-traffic-light.onrender.com/

## Description

Interactive web app that estimates the probability of a US recession in the next 12 months. It uses public data from FRED (Federal Reserve Bank of St. Louis) and a model on six indicators from five parts of the economy, and shows the result as a green, amber or red traffic light, along with its history, what drives it and a what-if simulator.

The goal is to make this kind of information, which today is mostly found in paid platforms or technical formats, accessible to anyone.

## What the app shows

- **Today's signal:** the current 12-month recession probability and its traffic light (green below 20%, amber from 20%, red from 35%), with the value 3 and 12 months ago.
- **What drives it:** how many probability points each indicator adds or removes, plus context indicators (unemployment, Sahm rule, payrolls, Fed funds rate).
- **History since 1971:** the probability over time with official NBER recessions shaded, a period selector and the walk-forward validation line.
- **Indicator explorer:** ten series, the six model inputs and four context indicators.
- **How good is the model?** walk-forward metrics and the track record before each recession since 1985.
- **What if…?** simulator: move the six model inputs and see how the signal would change.

## Data

Source: FRED (https://fred.stlouisfed.org), downloaded automatically when the app starts (the saved copy in `data/` is used if FRED is unreachable). Weekly series are averaged to monthly.

| Series | Description | Use |
|---|---|---|
| GS10, TB3MS | 10-year Treasury and 3-month T-bill | Yield curve (model) |
| BAA | Moody's Baa corporate bond yield | Credit spread over the 10-year (model) |
| NFCI | Chicago Fed National Financial Conditions Index, weekly | Financial conditions (model) |
| ICSA | Initial jobless claims, weekly | Labor market (model) |
| AWHMAN | Average weekly hours, manufacturing | Labor market (model) |
| PERMIT | Housing permits | Housing (model) |
| UNRATE, SAHMREALTIME, PAYEMS, FEDFUNDS | Unemployment, Sahm rule, payrolls, Fed funds rate | Context in the dashboard |
| USREC | Official NBER recession indicator | Target variable |

Monthly data from 1960 to the latest release; the model starts in 1971, when NFCI begins. Gaps of up to two months (October 2025, not published during the US government shutdown) are interpolated.

## Model

Target: whether a recession month occurs in any of the next 12 months.

| Input | Why |
|---|---|
| Lowest 10y – 3m spread over the past 12 months | The yield curve usually inverts 6–18 months before a recession (Estrella and Mishkin; New York Fed model) |
| Baa credit spread, 6-month change | Widening corporate spreads signal credit stress (Gilchrist and Zakrajšek) |
| NFCI | Broad stress in funding, credit and equity markets |
| Initial jobless claims, year on year (3-month average) | The fastest labor market data |
| Manufacturing weekly hours, 12-month change | Firms cut hours before they cut jobs |
| Building permits, year on year (3-month average) | Housing turns early in the cycle |

The model is the average of a regularized logistic regression (smooth and easy to read) and a random forest (captures non-linear effects). Eighteen candidate variables were scored one by one and in combinations; unemployment change, Sahm rule, payrolls, Fed funds changes, industrial production, oil prices, income and interaction terms added nothing out of sample and were left out.

**Validation (walk-forward).** The model is retrained every January from 1985 using only the months whose outcome was already known at that date, and scores the following 12 months, as if it had been run in real time.

| | First version (2 inputs, logistic) | Current model |
|---|---|---|
| ROC AUC | 0.81 | **0.90** |
| Brier score (constant guess: 0.137) | 0.149 | **0.104** |
| Recessions since 1985 flagged red in advance | | **4 of 4** (1990, 2001, 2008, 2020) |
| 2022–2024 average probability (no recession) | 82% | **52%** |

Limitations: the 2022–2024 false alarm is reduced but not gone (the yield curve, housing and factory hours all turned down); there are only 9 recessions since 1960; the data is today's revised data, not the data as first published.

**What drives it.** For each input, the app compares today's probability with the same month where that input is set to its historical median, in probability points.

## Structure

    app.py              Dash app (layout and callbacks)
    src/etl.py          FRED download and dataset building
    src/model.py        Model, validation, contributions, traffic light
    src/graphics.py     Plotly figures
    assets/style.css    Styles
    data/raw/           Downloaded FRED series
    data/processed/     Modelling dataset and saved walk-forward validation
    requirements.txt
    Procfile
    render.yaml

## Run locally

    python -m venv .venv
    .venv\Scripts\activate          (Windows)   |   source .venv/bin/activate   (Mac/Linux)
    pip install -r requirements.txt
    python app.py

Then open http://127.0.0.1:8050. Other commands:

    python -m src.etl      # refresh the data
    python -m src.model    # rerun the walk-forward validation (about 30 s) and print today's signal

## Deployment

Deployed on Render as a web service using `render.yaml` (build: `pip install -r requirements.txt`, start: `gunicorn app:server`).

## Work plan

| Dates | Task |
|---|---|
| Oct 5 | Proposal, repository and README |
| Oct 6 to 18 | Data pipeline and exploratory analysis |
| Oct 19 to Nov 1 | Model and validation |
| Nov 2 to 15 | Dash dashboard |
| Nov 16 to 22 | Deployment on Render |
| Nov 23 to 26 | Final adjustments and presentation |

Not investment advice.
