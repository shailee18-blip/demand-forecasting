"""Theme tokens and rendering helpers for Demand Forecast & Inventory."""

from html import escape
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

THEMES = {
    "Light": dict(
        page="#ECEDF7", panel="#F8F9FE", ink="#211D39", muted="#504B67",
        line="rgba(103,92,159,.24)", glass="rgba(255,255,255,.61)",
        highlight="rgba(255,255,255,.81)", shadow="rgba(57,44,108,.10)",
        tint="#E5DFFD", accent="#503582",
        bloom_a="#D6C9F5", bloom_b="#C3E3E9",
        mint="#A4D8C9", lavender="#B4A1E5", amber="#E8BD91", blue="#9CBFDF",
        actual="#444663", forecast="#6550A2", baseline="#236E75", band="rgba(147,121,213,.23)",
    ),
    "Dark": dict(
        page="#151426", panel="#25233C", ink="#F2EFFD", muted="#C0B8D6",
        line="rgba(188,174,238,.26)", glass="rgba(38,34,67,.60)",
        highlight="rgba(227,216,255,.12)", shadow="rgba(8,6,22,.31)",
        tint="#3A305F", accent="#E2CEFF",
        bloom_a="#3B2860", bloom_b="#1B4658",
        mint="#A6DCD1", lavender="#C6AFF4", amber="#EDC098", blue="#9EBDE7",
        actual="#DDD9ED", forecast="#CBB2FF", baseline="#8BDCCD", band="rgba(192,154,244,.23)",
    ),
}

CSS_PATH = Path(__file__).with_name("dashboard.css")


def apply_theme(name: str) -> dict[str, str]:
    """Apply contrast-aware glass and chart tokens to the browser and Plotly charts."""
    theme = THEMES[name]
    variables = "".join(f"--{key}:{value};" for key, value in theme.items())
    css = CSS_PATH.read_text(encoding="utf-8")
    st.html(f"<style>:root{{{variables}color-scheme:{name.lower()};}}{css}</style>")
    return theme


def heading(title: str, description: str, context: str) -> None:
    """Render the page title and reporting scope."""
    st.html(
        f'<div class="page-heading"><p class="context">{escape(context)}</p>'
        f'<h1>{escape(title)}</h1><p>{escape(description)}</p></div>'
    )


def kpis(cards: list[tuple[str, str, str]]) -> None:
    """Show evenly spaced, responsive KPI cards with metric context."""
    items = "".join(
        f'<div class="kpi"><div class="label">{escape(label)}</div>'
        f'<div class="value">{escape(value)}</div><div class="note">{escape(note)}</div></div>'
        for label, value, note in cards
    )
    st.html(f'<div class="kpi-row">{items}</div>')


def table(frame: pd.DataFrame, label: str) -> None:
    """Render a scrollable, theme-aware table with native table semantics."""
    st.html(
        f'<div class="table-scroll" tabindex="0" role="region" aria-label="{escape(label)}">'
        f'{frame.to_html(index=False, border=0, float_format=lambda value: f"{value:,.2f}")}</div>'
    )


def chart(fig: go.Figure, theme: dict[str, str], height: int = 310, left: int = 8) -> None:
    """Style every Plotly chart to follow the active theme."""
    fig.update_layout(
        template="none", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", dragmode=False,
        font=dict(family="Manrope, Segoe UI, sans-serif", color=theme["muted"], size=12),
        margin=dict(l=left, r=16, t=30, b=12), height=height,
        legend=dict(orientation="h", y=1.03, x=0, font=dict(size=11)),
        hoverlabel=dict(bgcolor=theme["panel"], font_color=theme["ink"], bordercolor=theme["line"]),
    )
    fig.update_xaxes(gridcolor=theme["line"], zerolinecolor=theme["line"], automargin=True, fixedrange=True)
    fig.update_yaxes(gridcolor=theme["line"], zerolinecolor=theme["line"], automargin=True, fixedrange=True)
    st.plotly_chart(
        fig, use_container_width=True, theme=None,
        config={"displayModeBar": False, "scrollZoom": False, "doubleClick": False},
    )


def bars(
    values: pd.Series, color: str | list[str], unit: str, *, horizontal: bool = False,
) -> go.Figure:
    """Make a labeled single-series bar chart with explicit units."""
    if horizontal:
        return go.Figure(go.Bar(
            x=values.to_numpy(), y=values.index.astype(str), orientation="h",
            marker_color=color, hovertemplate=f"%{{y}} · %{{x:,.2f}} {unit}<extra></extra>",
        )).update_xaxes(title=unit).update_yaxes(categoryorder="array", categoryarray=list(values.index.astype(str)))
    return go.Figure(go.Bar(
        x=values.index.astype(str), y=values.to_numpy(), marker_color=color,
        hovertemplate=f"%{{x}} · %{{y:,.2f}} {unit}<extra></extra>",
    )).update_yaxes(title=unit)
