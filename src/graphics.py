"""Plotly figures for the dashboard."""

import pandas as pd
import plotly.graph_objects as go

from src.model import GREEN_BELOW, RED_FROM

# Palette (validated reference palette from the dataviz guidelines)
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e6e5e1"
RECESSION_FILL = "rgba(82, 81, 78, 0.14)"
SERIES_1 = "#2a78d6"  # blue
SERIES_2 = "#eb6834"  # orange
RAISES = "#e34948"    # diverging red: pushes the probability up
LOWERS = "#2a78d6"    # diverging blue: pushes it down

STATUS = {
    "green": {"color": "#0ca30c", "label": "Green", "text": "Low risk"},
    "amber": {"color": "#fab219", "label": "Amber", "text": "Elevated risk"},
    "red": {"color": "#d03b3b", "label": "Red", "text": "High risk"},
}

FONT = "Inter, -apple-system, Segoe UI, Roboto, sans-serif"


def _base_layout(fig: go.Figure, height: int, **kwargs) -> go.Figure:
    kwargs.setdefault("margin", dict(l=48, r=16, t=16, b=40))
    fig.update_layout(
        height=height,
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font=dict(family=FONT, size=13, color=TEXT_SECONDARY),
        hoverlabel=dict(bgcolor="white", bordercolor=GRID, font=dict(family=FONT, color=TEXT)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        **kwargs,
    )
    fig.update_xaxes(showgrid=False, linecolor=GRID, ticks="outside", tickcolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID)
    return fig


def _recession_periods(usrec: pd.Series) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Start and end dates of each block of consecutive recession months."""
    flag = usrec.fillna(0).astype(int)
    starts = flag.index[(flag == 1) & (flag.shift(1, fill_value=0) == 0)]
    ends = flag.index[(flag == 1) & (flag.shift(-1, fill_value=0) == 0)]
    return [(s, e + pd.offsets.MonthEnd(0)) for s, e in zip(starts, ends)]


def _add_recessions(fig: go.Figure, usrec: pd.Series) -> None:
    for start, end in _recession_periods(usrec):
        fig.add_vrect(x0=start, x1=end, fillcolor=RECESSION_FILL, line_width=0, layer="below")


def _reference_line(fig: go.Figure, y: float, text: str | None) -> None:
    """Dotted reference line, labelled in the right margin so it never covers the data."""
    fig.add_hline(y=y, line=dict(color=TEXT_SECONDARY, width=1, dash="dot"))
    if text:
        fig.add_annotation(
            x=1, xref="paper", xanchor="left", xshift=6, y=y, yref="y",
            text=text, showarrow=False, align="left",
            font=dict(size=11, color=TEXT_SECONDARY),
        )


def probability_history(
    df: pd.DataFrame,
    probability: pd.Series,
    out_of_sample: pd.Series | None = None,
    start: str | None = None,
) -> go.Figure:
    """12-month recession probability over time, with NBER recessions shaded."""
    if start is not None:
        df = df[df.index >= start]
        probability = probability[probability.index >= start]
        if out_of_sample is not None:
            out_of_sample = out_of_sample[out_of_sample.index >= start]

    fig = go.Figure()
    _add_recessions(fig, df["USREC"])

    # Traffic light bands as thin reference lines, labelled at the right edge
    for level, name in [(GREEN_BELOW, "Amber"), (RED_FROM, "Red")]:
        _reference_line(fig, level, f"{name}<br>{level:.0%}")

    fig.add_trace(go.Scatter(
        x=probability.index, y=probability, name="Model (all data)",
        mode="lines", line=dict(color=SERIES_1, width=2),
        hovertemplate="%{y:.0%}<extra>Model</extra>",
    ))
    if out_of_sample is not None and len(out_of_sample):
        fig.add_trace(go.Scatter(
            x=out_of_sample.index, y=out_of_sample, name="Out-of-sample (trained before 2000)",
            mode="lines", line=dict(color=SERIES_2, width=2),
            hovertemplate="%{y:.0%}<extra>Out-of-sample</extra>",
        ))
    # Legend entry for the shaded bands
    fig.add_trace(go.Scatter(
        x=[None], y=[None], mode="markers", name="NBER recession",
        marker=dict(symbol="square", size=12, color=RECESSION_FILL), hoverinfo="skip",
    ))

    _base_layout(fig, height=380, hovermode="x unified", margin=dict(l=48, r=64, t=16, b=40))
    fig.update_yaxes(range=[0, 1], tickformat=".0%")
    fig.update_xaxes(hoverformat="%b %Y")
    return fig


def contributions_bar(contrib: pd.Series, labels: dict[str, str]) -> go.Figure:
    """Horizontal bars: how much each variable pushes the probability up or down."""
    contrib = contrib.sort_values()
    colors = [RAISES if v > 0 else LOWERS for v in contrib]
    names = [labels[k] for k in contrib.index]
    text = [f"{'+' if v > 0 else ''}{v:.2f}" for v in contrib]

    fig = go.Figure(go.Bar(
        x=contrib.values, y=names, orientation="h",
        marker=dict(color=colors, cornerradius=4), width=0.5,
        text=text, textposition="outside", textfont=dict(color=TEXT),
        hovertemplate="%{y}<br>Push on log-odds: %{x:+.2f}<extra></extra>",
        cliponaxis=False,
    ))
    _base_layout(fig, height=200, showlegend=False, margin=dict(l=16, r=48, t=8, b=36))
    limit = max(1.0, contrib.abs().max() * 1.4)
    fig.update_xaxes(range=[-limit, limit], zeroline=True, zerolinecolor=TEXT_SECONDARY,
                     zerolinewidth=1, showgrid=True, gridcolor=GRID,
                     title=dict(text="← lowers risk     raises risk →", font=dict(size=12)))
    fig.update_yaxes(showgrid=False, automargin=True)
    return fig


INDICATORS = {
    "spread": {
        "label": "Yield curve: 10-year minus 3-month (pp)",
        "reference": 0.0, "reference_text": "Inverted<br>below 0", "format": ".2f",
    },
    "UNRATE": {
        "label": "Unemployment rate (%)",
        "reference": None, "reference_text": None, "format": ".1f",
    },
    "SAHMREALTIME": {
        "label": "Sahm rule indicator (pp)",
        "reference": 0.5, "reference_text": "Signal<br>at 0.5", "format": ".2f",
    },
    "unrate_chg_12m": {
        "label": "Change in unemployment over 12 months (pp)",
        "reference": 0.0, "reference_text": None, "format": ".2f",
    },
}


def indicator_history(df: pd.DataFrame, column: str, start: str | None = None) -> go.Figure:
    spec = INDICATORS[column]
    if start is not None:
        df = df[df.index >= start]

    fig = go.Figure()
    _add_recessions(fig, df["USREC"])
    if spec["reference"] is not None:
        _reference_line(fig, spec["reference"], spec["reference_text"])
    fig.add_trace(go.Scatter(
        x=df.index, y=df[column], mode="lines", name=spec["label"],
        line=dict(color=SERIES_1, width=2),
        hovertemplate=f"%{{y:{spec['format']}}}<extra></extra>",
    ))
    _base_layout(fig, height=320, showlegend=False, hovermode="x unified",
                 margin=dict(l=48, r=64, t=16, b=40))
    fig.update_xaxes(hoverformat="%b %Y")
    return fig
