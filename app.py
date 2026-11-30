"""Recession Traffic Light: Dash app.

Local:   python app.py              -> http://127.0.0.1:8050
Render:  gunicorn app:server
"""

import os

import pandas as pd
from dash import Dash, Input, Output, dcc, html

from src import etl, graphics, model

# ---------------------------------------------------------------------------
# Data and model (refreshed from FRED at start-up, saved copy as fallback)
# ---------------------------------------------------------------------------
if os.environ.get("REFRESH_DATA", "1") == "1":
    try:
        etl.run()
    except Exception as exc:  # keep the app up with the saved data
        print(f"Data refresh failed ({exc}); using saved dataset")

df = model.load_dataset()
clf = model.train(df)
probability = model.predict(clf, df)
validation = model.validate(df)

latest = df.iloc[-1]
latest_date = df.index[-1]
latest_p = float(probability.iloc[-1])
latest_status = model.traffic_light(latest_p)
latest_contrib = model.contributions(clf, latest)

SHORT_LABELS = {
    "spread_min_12m": "Yield curve (12m low)",
    "unrate_chg_12m": "Unemployment change",
}

PERIODS = {"10y": 10, "25y": 25, "all": None}


def period_start(key: str) -> str | None:
    years = PERIODS[key]
    if years is None:
        return None
    return str((latest_date - pd.DateOffset(years=years)).date())


# ---------------------------------------------------------------------------
# Components
# ---------------------------------------------------------------------------
def traffic_light(status: str, size: str = "large") -> html.Div:
    lamps = [
        html.Div(
            className="lamp" + (" on" if key == status else ""),
            style={"--lamp": graphics.STATUS[key]["color"]},
            title=graphics.STATUS[key]["label"],
        )
        for key in ["red", "amber", "green"]
    ]
    return html.Div(lamps, className=f"light light-{size}", role="img",
                    **{"aria-label": f"Traffic light: {graphics.STATUS[status]['label']}"})


def status_text(status: str, p: float) -> list:
    s = graphics.STATUS[status]
    return [
        html.Div(f"{p:.0%}", className="hero-number"),
        html.Div("probability of a US recession in the next 12 months", className="hero-caption"),
        html.Div([html.Span(className="dot", style={"background": s["color"]}),
                  f"{s['label']}: {s['text']}"], className="status-pill"),
    ]


def stat_tile(label: str, value: str, note: str = "") -> html.Div:
    return html.Div([
        html.Div(label, className="tile-label"),
        html.Div(value, className="tile-value"),
        html.Div(note, className="tile-note"),
    ], className="tile")


def card(title: str, children, subtitle: str | None = None, extra_class: str = "") -> html.Section:
    header = [html.H2(title)]
    if subtitle:
        header.append(html.P(subtitle, className="card-subtitle"))
    return html.Section([html.Div(header, className="card-header"), *children],
                        className=f"card {extra_class}".strip())


GRAPH_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}

def probability_ago(months: int) -> float:
    return float(probability.iloc[-1 - months])


sahm_note = "Signal at 0.5" if latest["SAHMREALTIME"] < 0.5 else "Above 0.5: recession signal"
spread_note = "Inverted" if latest["spread"] < 0 else "Not inverted"

# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------
app = Dash(
    __name__,
    title="Recession Traffic Light",
    meta_tags=[{"name": "viewport", "content": "width=device-width, initial-scale=1"}],
)
server = app.server

app.layout = html.Main([
    html.Header([
        html.Div([
            html.H1("Recession Traffic Light"),
            html.P("How likely is a US recession in the next 12 months? "
                   "A logistic regression on public Federal Reserve (FRED) data."),
        ]),
        html.Div(f"Data to {latest_date:%B %Y}", className="as-of"),
    ], className="page-header"),

    # Row 1: headline + drivers
    html.Div([
        card("Today's signal", [
            html.Div([traffic_light(latest_status), html.Div(status_text(latest_status, latest_p))],
                     className="hero"),
            html.Div([
                stat_tile("3 months ago", f"{probability_ago(3):.0%}",
                          graphics.STATUS[model.traffic_light(probability_ago(3))]["label"]),
                stat_tile("12 months ago", f"{probability_ago(12):.0%}",
                          graphics.STATUS[model.traffic_light(probability_ago(12))]["label"]),
                stat_tile("Peak, past 2 years", f"{probability.iloc[-24:].max():.0%}",
                          f"{probability.iloc[-24:].idxmax():%b %Y}"),
            ], className="tiles tiles-3"),
            html.P(f"Green below {model.GREEN_BELOW:.0%}, amber from {model.GREEN_BELOW:.0%}, "
                   f"red from {model.RED_FROM:.0%}.", className="footnote"),
        ], extra_class="span-5"),
        card("What drives it", [
            dcc.Graph(figure=graphics.contributions_bar(latest_contrib, SHORT_LABELS),
                      config={**GRAPH_CONFIG, "displayModeBar": False}),
            html.Div([
                stat_tile("10y – 3m spread", f"{latest['spread']:+.2f} pp", spread_note),
                stat_tile("Lowest spread, 12m", f"{latest['spread_min_12m']:+.2f} pp", "Model input"),
                stat_tile("Unemployment", f"{latest['UNRATE']:.1f}%",
                          f"{latest['unrate_chg_12m']:+.2f} pp vs a year ago"),
                stat_tile("Sahm rule", f"{latest['SAHMREALTIME']:.2f}", sahm_note),
            ], className="tiles"),
        ], subtitle="Each variable's push on the model, relative to its historical average",
            extra_class="span-7"),
    ], className="grid"),

    # Row 2: history
    card("Recession probability since 1960", [
        html.Div([
            dcc.RadioItems(
                id="period", value="all", inline=True, className="segmented",
                options=[{"label": "10 years", "value": "10y"},
                         {"label": "25 years", "value": "25y"},
                         {"label": "Since 1960", "value": "all"}],
            ),
            dcc.Checklist(
                id="show-oos", value=[], inline=True, className="check",
                options=[{"label": " Show out-of-sample validation", "value": "oos"}],
            ),
        ], className="controls"),
        dcc.Graph(id="history", config=GRAPH_CONFIG),
        html.P([
            f"Validation: trained only on 1960–1999 and tested on {model.TEST_START[:4]} onwards, "
            f"the model ranks months ahead of a recession correctly {validation.auc:.0%} of the time "
            f"(ROC AUC {validation.auc:.2f}). It warned before 2001, 2008 and 2020, "
            "but gave a false alarm in 2022–2024, when the yield curve inverted and no recession followed.",
        ], className="footnote"),
    ], subtitle="Grey bands are official NBER recessions"),

    # Row 3: indicators + simulator
    html.Div([
        card("Explore the indicators", [
            html.Div([
                dcc.Dropdown(
                    id="indicator", value="spread", clearable=False, className="dropdown",
                    options=[{"label": v["label"], "value": k} for k, v in graphics.INDICATORS.items()],
                ),
            ], className="controls"),
            dcc.Graph(id="indicator-graph", config=GRAPH_CONFIG),
        ], subtitle="Uses the same period as the chart above", extra_class="span-7"),

        card("What if…?", [
            html.Label("Lowest 10y – 3m spread over the past 12 months (pp)", className="slider-label"),
            dcc.Slider(id="sim-spread", min=-3, max=4, step=0.1,
                       value=round(float(latest["spread_min_12m"]), 1),
                       marks={i: f"{i:+d}" if i else "0" for i in range(-3, 5)},
                       tooltip={"placement": "bottom", "always_visible": False}),
            html.Label("Change in unemployment over 12 months (pp)", className="slider-label"),
            dcc.Slider(id="sim-unrate", min=-2, max=4, step=0.1,
                       value=round(float(latest["unrate_chg_12m"]), 1),
                       marks={i: f"{i:+d}" if i else "0" for i in range(-2, 5)},
                       tooltip={"placement": "bottom", "always_visible": False}),
            html.Div(id="sim-result", className="hero hero-small"),
        ], subtitle="Move the inputs to see how the signal would change. Starts at today's values.",
            extra_class="span-5"),
    ], className="grid"),

    html.Footer([
        html.P([
            "Data: ", html.A("FRED, Federal Reserve Bank of St. Louis", href="https://fred.stlouisfed.org",
                             target="_blank"),
            " (GS10, TB3MS, UNRATE, SAHMREALTIME, USREC). Refreshed when the app starts. "
            "Model: logistic regression, scikit-learn. Not investment advice.",
        ]),
        html.P("Hugo Raggini Paternain · DAVD 2026–2027 · ICAI"),
    ], className="page-footer"),
])


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------
@app.callback(Output("history", "figure"), Input("period", "value"), Input("show-oos", "value"))
def update_history(period, show_oos):
    oos = validation.probabilities if "oos" in show_oos else None
    return graphics.probability_history(df, probability, oos, start=period_start(period))


@app.callback(Output("indicator-graph", "figure"), Input("indicator", "value"), Input("period", "value"))
def update_indicator(column, period):
    return graphics.indicator_history(df, column, start=period_start(period))


@app.callback(Output("sim-result", "children"), Input("sim-spread", "value"), Input("sim-unrate", "value"))
def update_simulation(spread_min, unrate_chg):
    row = pd.DataFrame({"spread_min_12m": [spread_min], "unrate_chg_12m": [unrate_chg]})
    p = float(model.predict(clf, row).iloc[0])
    status = model.traffic_light(p)
    delta = p - latest_p
    change = "same as today" if abs(delta) < 0.005 else f"{delta:+.0%} vs today"
    return [
        traffic_light(status, size="small"),
        html.Div([
            html.Div(f"{p:.0%}", className="hero-number"),
            html.Div(f"{graphics.STATUS[status]['label']} · {change}", className="hero-caption"),
        ]),
    ]


if __name__ == "__main__":
    app.run(debug=True)
