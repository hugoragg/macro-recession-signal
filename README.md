# Recession Traffic Light

Author: Hugo Raggini Paternain · DAVD 2026–2027 · ICAI

**Live app:** _pending deployment on Render_

## Description

Interactive web app that estimates the probability of a US recession in the next 12 months. It uses public data from FRED (Federal Reserve Bank of St. Louis) and a logistic regression model, and shows the result as a green, amber or red traffic light, along with its historical evolution and the variables that drive it.

The goal is to make this kind of information, which today is mostly found in paid platforms or technical formats, accessible to anyone.

## What the app shows

- **Today's signal:** the current 12-month recession probability and its traffic light (green below 20%, amber from 20%, red from 50%), with the value 3 and 12 months ago.
- **What drives it:** how much each variable pushes the probability up or down, plus the key indicators (yield curve, unemployment, Sahm rule).
- **History since 1960:** the probability over time with official NBER recessions shaded, a period selector and an optional out-of-sample validation line.
- **Indicator explorer:** the history of each input series.
- **What if…?** simulator: move the yield curve and unemployment inputs and see how the signal would change.

## Data

Source: FRED (https://fred.stlouisfed.org), downloaded automatically when the app starts (the saved copy in `data/` is used if FRED is unreachable).

| Series | Description |
|---|---|
| GS10, TB3MS | 10-year Treasury and 3-month T-bill (yield curve) |
| UNRATE | Unemployment rate |
| SAHMREALTIME | Sahm rule indicator |
| USREC | Official NBER recession indicator (target variable) |

Monthly data from 1960 to the latest release. The October 2025 unemployment figure was never published (US government shutdown) and is interpolated.

## Model

Logistic regression (scikit-learn, standardised inputs). Target: whether a recession month occurs in any of the next 12 months.

| Input | Why |
|---|---|
| Lowest 10y – 3m spread over the past 12 months | The yield curve usually inverts 6–18 months before a recession and often re-steepens just before it starts |
| Change in unemployment over 12 months | A rising unemployment rate is an early sign of a downturn |

The Sahm rule is shown in the dashboard but is not a model input: it is 0.85 correlated with the unemployment change, and using both flips its coefficient to an uninterpretable negative sign.

**Validation.** Trained only on 1960–1999 and tested on 2000 onwards (2001, 2008 and 2020 recessions, never seen by the model): ROC AUC 0.77. The model warned ahead of all three recessions, but gave a false alarm in 2022–2024, when the yield curve inverted deeply and no recession followed.

## Structure

    app.py              Dash app (layout and callbacks)
    src/etl.py          FRED download and dataset building
    src/model.py        Model, validation, contributions, traffic light
    src/graphics.py     Plotly figures
    assets/style.css    Styles
    data/raw/           Downloaded FRED series
    data/processed/     Modelling dataset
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
    python -m src.model    # print validation results and today's signal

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
