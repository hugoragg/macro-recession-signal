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
validation = model.validate(df)  # walk-forward run saved by `python -m src.model`
track_record = model.episodes(validation.probabilities, df["USREC"])

latest = df.loc[probability.index[-1]]
latest_date = probability.index[-1]
latest_p = float(probability.iloc[-1])
latest_status = model.traffic_light(latest_p)
latest_contrib = model.contributions(clf, latest)

PERIODS = {"10y": 10, "25y": 25, "all": None}


def period_start(key: str) -> str | None:
    years = PERIODS[key]
    if years is None:
        return None
    return str((latest_date - pd.DateOffset(years=years)).date())


def probability_ago(months: int) -> float:
    return float(probability.iloc[-1 - months])


# Simulator sliders: (feature, label, min, max, step, marks)
SLIDERS = [
    ("spread_min_12m", "Yield curve: lowest 10y – 3m spread, past 12 months (pp)", -3, 4, 0.1,
     {i: f"{i:+d}" if i else "0" for i in range(-3, 5)}),
    ("credit_chg_6m", "Credit spread, change over 6 months (pp)", -1, 2, 0.05,
     {i: f"{i:+d}" if i else "0" for i in range(-1, 3)}),
    ("nfci", "Financial conditions, NFCI (above 0 = tighter)", -1, 3, 0.05,
     {i: f"{i:+d}" if i else "0" for i in range(-1, 4)}),
    ("claims_yoy", "Initial jobless claims, year on year (%)", -40, 80, 1,
     {i: f"{i:+d}" if i else "0" for i in range(-40, 81, 20)}),
    ("hours_chg_12m", "Manufacturing weekly hours, change over 12 months", -2, 1.5, 0.1,
     {i: f"{i:+d}" if i else "0" for i in range(-2, 2)}),
    ("permit_yoy", "Building permits, year on year (%)", -50, 40, 1,
     {i: f"{i:+d}" if i else "0" for i in range(-50, 41, 25)}),
]


def slider_value(feature: str, lo: float, hi: float, step: float) -> float:
    value = min(max(float(latest[feature]), lo), hi)
    return round(round(value / step) * step, 2)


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


def track_record_table() -> html.Table:
    rows = []
    for _, r in track_record.iterrows():
        first = r["first_red"]
        result = f"Red from {first:%b %Y}" if pd.notna(first) else "No red warning"
        rows.append(html.Tr([
            html.Td(f"{r['recession']:%Y} recession"),
            html.Td(f"{r['peak']:.0%}", className="num"),
            html.Td(result, className="ok" if pd.notna(first) else "warn"),
        ]))
    fa = validation.probabilities["2022":"2024"]
    rows.append(html.Tr([
        html.Td("2022–2024 (no recession)"),
        html.Td(f"{fa.max():.0%}", className="num"),
        html.Td(f"False alarm: {(fa >= model.RED_FROM).sum()} months red", className="warn"),
    ]))
    return html.Table([
        html.Thead(html.Tr([html.Th("Episode"), html.Th("Peak", className="num"), html.Th("Result")])),
        html.Tbody(rows),
    ], className="table")


GRAPH_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}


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
            html.P("How likely is a US recession in the next 12 months? A model on six indicators "
                   "from public Federal Reserve (FRED) data: the yield curve, credit, financial "
                   "conditions, jobless claims, factory hours and housing."),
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
                   f"red from {model.RED_FROM:.0%}. The long-run average is about 16%.",
                   className="footnote"),
        ], extra_class="span-5"),
        card("What drives it", [
            dcc.Graph(figure=graphics.contributions_bar(latest_contrib, model.SHORT_LABELS),
                      config={**GRAPH_CONFIG, "displayModeBar": False}),
            html.Div([
                stat_tile("Yield curve", f"{latest['spread']:+.2f} pp",
                          f"12-month low {latest['spread_min_12m']:+.2f} pp"),
                stat_tile("Credit spread", f"{latest['credit_spread']:.2f} pp",
                          f"{latest['credit_chg_6m']:+.2f} pp in 6 months"),
                stat_tile("Financial conditions", f"{latest['nfci']:+.2f}",
                          "Looser than average" if latest["nfci"] < 0 else "Tighter than average"),
                stat_tile("Jobless claims", f"{latest['claims_yoy']:+.1f}%", "vs a year ago"),
                stat_tile("Factory hours", f"{latest['AWHMAN']:.1f} h",
                          f"{latest['hours_chg_12m']:+.1f} h vs a year ago"),
                stat_tile("Building permits", f"{latest['permit_yoy']:+.1f}%", "vs a year ago"),
            ], className="tiles tiles-3"),
        ], subtitle="Probability points each indicator adds or removes, compared with its typical level",
            extra_class="span-7"),
    ], className="grid"),

    # Row 2: history
    card("Recession probability since 1971", [
        html.Div([
            dcc.RadioItems(
                id="period", value="all", inline=True, className="segmented",
                options=[{"label": "10 years", "value": "10y"},
                         {"label": "25 years", "value": "25y"},
                         {"label": "Since 1971", "value": "all"}],
            ),
            dcc.Checklist(
                id="show-oos", value=["oos"], inline=True, className="check",
                options=[{"label": " Show walk-forward validation", "value": "oos"}],
            ),
        ], className="controls"),
        dcc.Graph(id="history", config=GRAPH_CONFIG),
        html.P("The orange line is what the model would have said at the time: it is retrained every "
               f"January from {model.TEST_START_YEAR} using only data available then. "
               "The blue line uses all data and is shown for reference.", className="footnote"),
    ], subtitle="Grey bands are official NBER recessions. Starts in 1971, when the financial "
                "conditions index begins."),

    # Row 3: indicators + model card
    html.Div([
        card("Explore the indicators", [
            html.Div([
                dcc.Dropdown(
                    id="indicator", value="spread", clearable=False, className="dropdown",
                    options=[{"label": v["label"], "value": k} for k, v in graphics.INDICATORS.items()],
                ),
            ], className="controls"),
            dcc.Graph(id="indicator-graph", config=GRAPH_CONFIG),
            html.P("The six model inputs. The model uses the yield curve's 12-month low and the credit "
                   "spread's 6-month change. Uses the same period as the chart above.", className="footnote"),
        ], extra_class="span-7"),

        card("How good is the model?", [
            html.Div([
                stat_tile("ROC AUC", f"{validation.auc:.2f}", "1 = perfect, 0.5 = coin flip"),
                stat_tile("Brier score", f"{validation.brier:.3f}",
                          f"vs {validation.brier_baseline:.3f} guessing the average"),
            ], className="tiles tiles-2"),
            html.H3("Walk-forward track record since 1985"),
            track_record_table(),
            html.P("Peak: highest probability in the 18 months before the recession started. "
                   "In 2022–2024 the yield curve, housing and factory hours all pointed to a recession "
                   "that did not come; most published models made the same call.",
                   className="footnote"),
        ], subtitle="Validated as if run in real time, without looking ahead", extra_class="span-5"),
    ], className="grid"),

    # Row 4: simulator
    card("What if…?", [
        html.Div([
            html.Div([
                html.Div([
                    html.Label(label, className="slider-label"),
                    dcc.Slider(id=f"sim-{feature}", min=lo, max=hi, step=step,
                               value=slider_value(feature, lo, hi, step), marks=marks,
                               tooltip={"placement": "bottom", "always_visible": False}),
                ]) for feature, label, lo, hi, step, marks in SLIDERS
            ], className="sliders"),
            html.Div(id="sim-result", className="hero hero-small sim-result"),
        ], className="sim-grid"),
    ], subtitle="Move the six model inputs to see how the signal would change. Starts at today's values."),

    html.Footer([
        html.P([
            "Data: ", html.A("FRED, Federal Reserve Bank of St. Louis", href="https://fred.stlouisfed.org",
                             target="_blank"),
            " (GS10, TB3MS, BAA, NFCI, ICSA, AWHMAN, PERMIT, USREC). "
            "Refreshed when the app starts. Model: average of a regularized logistic regression and a "
            "random forest (scikit-learn). Uses today's revised data, not the data as first published. "
            "Not investment advice.",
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


@app.callback(Output("sim-result", "children"), [Input(f"sim-{s[0]}", "value") for s in SLIDERS])
def update_simulation(*values):
    defaults = [slider_value(f, lo, hi, step) for f, _, lo, hi, step, _ in SLIDERS]
    if list(values) == defaults:
        p = latest_p  # sliders untouched: show today's exact value, not the rounded inputs
    else:
        row = pd.DataFrame({s[0]: [v] for s, v in zip(SLIDERS, values)})
        p = float(clf.predict_proba(row)[0])
    status = model.traffic_light(p)
    delta = p - latest_p
    change = "same as today" if abs(delta) < 0.005 else f"{delta * 100:+.0f} pp vs today"
    return [
        traffic_light(status, size="small"),
        html.Div([
            html.Div(f"{p:.0%}", className="hero-number"),
            html.Div(f"{graphics.STATUS[status]['label']} · {change}", className="hero-caption"),
        ]),
    ]


if __name__ == "__main__":
    app.run(debug=True)
