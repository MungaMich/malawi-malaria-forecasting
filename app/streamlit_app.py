"""Malawi malaria forecasts: explore them, and see what weather adds."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.colors import sample_colorscale

DATA = Path(__file__).parent / "data"
BLUE, ORANGE, GREY, DARK = "#257de0", "#f47230", "#8a8983", "#33322f"
HORIZONS = {"1 month": 1, "3 months": 3, "6 months": 6}
MODELS = ["Last value", "Same month last year", "Regression", "Regression + weather", "Boosted trees", "Boosted trees + weather"]

st.set_page_config(page_title="Malaria forecasts for Malawi", page_icon="🦟", layout="centered")


@st.cache_data
def load():
    forecasts = pd.read_csv(DATA / "forecasts.csv", parse_dates=["target"])
    districts = json.loads((DATA / "districts.geojson").read_text())
    return forecasts, pd.read_csv(DATA / "weather_effect.csv"), pd.read_csv(DATA / "planted_effects.csv"), districts


def show(figure, height=340, **layout):
    figure.update_layout(height=height, margin=dict(l=0, r=0, t=10, b=0),
                         legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0), **layout)
    st.plotly_chart(figure)


def typical_miss(rows, model):
    """Average miss as a multiple: 1.5 means too high or too low by a factor of 1.5."""
    return np.exp(np.log(rows[model] / rows["Actual"]).abs().mean())


def district_map(values):
    """Colour each district outline by its value, from pale (low) to dark (high)."""
    scale = [[0, "#d3e6fb"], [1, "#0f3f7d"]]
    low, high = values.min(), values.max()
    figure = go.Figure()
    for area in districts["features"]:
        name = area["id"]
        color = sample_colorscale(scale, (values[name] - low) / (high - low))[0]
        for outline, *_ in area["geometry"]["coordinates"]:
            x, y = zip(*outline)
            figure.add_scatter(x=x, y=y, mode="lines", fill="toself", fillcolor=color, line=dict(color="white", width=1),
                               hoveron="fills", hoverinfo="text", text=f"{name}: {values[name]:.2f} times", showlegend=False)
    # An invisible point that carries the colour scale
    figure.add_scatter(x=[None], y=[None], mode="markers", showlegend=False, marker=dict(
        color=[low], cmin=low, cmax=high, colorscale=scale, showscale=True,
        colorbar=dict(title="Typical<br>miss (times)", thickness=12, len=0.6)))
    figure.update_xaxes(visible=False)
    figure.update_yaxes(visible=False, scaleanchor="x", scaleratio=1.03)
    return figure


forecasts, effect, planted, districts = load()

st.title("Malaria forecasts for Malawi")
st.write("How well can monthly malaria cases be forecast in 27 districts, and does weather data help?")
st.info("A research demonstration on past data, 2019 to 2023. Do not use it for health decisions.")

explore, compare, weather = st.tabs(["Explore a district", "Compare districts", "Does weather help?"])

with explore:
    names = sorted(forecasts["district"].unique())
    left, middle, right = st.columns(3)
    district = left.selectbox("District", names, index=names.index("Salima"))
    horizon = middle.selectbox("Forecast made", HORIZONS, index=1, format_func=lambda x: f"{x} ahead")
    model = right.selectbox("Method", MODELS, index=2)
    view = forecasts[(forecasts["district"] == district) & (forecasts["horizon"] == HORIZONS[horizon])]

    st.subheader(f"{district}: actual cases and forecasts made {horizon} ahead")
    figure = go.Figure()
    for column, name, color, dash in [("Actual", "Actual", DARK, "solid"), (model, "Forecast", BLUE, "dash")]:
        figure.add_scatter(x=view["target"], y=view[column], name=name, mode="lines",
                           line=dict(color=color, width=2.5, dash=dash),
                           hovertemplate="%{x|%B %Y}: %{y:,.0f} cases<extra>" + name + "</extra>")
    show(figure, 340, yaxis=dict(title="Cases a month", rangemode="tozero"))

    miss, simple = typical_miss(view, model), typical_miss(view, "Same month last year")
    first, second = st.columns(2)
    first.metric("Typical miss, this method", f"{miss:.2f} times")
    second.metric("Typical miss, same month last year", f"{simple:.2f} times")
    st.write(
        "A miss of 1.5 times means the forecast was typically too high or too low by a factor of 1.5. "
        "Exactly right would be 1. Every forecast used only what was known when it was made."
    )

with compare:
    horizon = st.selectbox("Forecast made", HORIZONS, index=1, format_func=lambda x: f"{x} ahead", key="map_horizon")
    rows = forecasts[forecasts["horizon"] == HORIZONS[horizon]]
    by_district = pd.Series({name: typical_miss(group, "Regression") for name, group in rows.groupby("district")})

    st.subheader("Where are forecasts most reliable?")
    show(district_map(by_district), 560)
    best, worst = by_district.idxmin(), by_district.idxmax()
    st.write(
        f"The regression without weather misses least in **{best}** ({by_district[best]:.2f} times) and most in "
        f"**{worst}** ({by_district[worst]:.2f} times). Darker districts are harder to forecast."
    )
    with st.expander("See every method, all districts together"):
        table = pd.DataFrame({"Method": MODELS, "Typical miss": [typical_miss(rows, name) for name in MODELS]})
        st.dataframe(table, hide_index=True,
                     column_config={"Typical miss": st.column_config.NumberColumn(format="%.2f times")})
    st.caption("Likoma, a small island district, is not in the data. The map draws each city as part of its district.")

with weather:
    st.subheader("What happens to the error when weather is added")
    method = st.radio("Method", ["Regression", "Boosted trees"], horizontal=True)
    chosen = effect[effect["method"] == method]
    colors = [ORANGE if low > 0 else BLUE if high < 0 else GREY for low, high in zip(chosen["low"], chosen["high"])]
    figure = go.Figure()
    for row, color in zip(chosen.itertuples(), colors):
        label = f"{row.horizon} month{'s' if row.horizon > 1 else ''} ahead"
        figure.add_scatter(x=[row.low, row.high], y=[label] * 2, mode="lines", line=dict(color=color, width=4), hoverinfo="skip")
        figure.add_scatter(x=[row.change], y=[label], mode="markers", marker=dict(color=color, size=13),
                           hovertemplate=f"%{{x:+.1f}}% (95% interval {row.low:+.1f}% to {row.high:+.1f}%)<extra></extra>")
    figure.add_vline(x=0, line=dict(color=DARK, width=1))
    show(figure, 240, showlegend=False, yaxis=dict(autorange="reversed"),
         xaxis=dict(title="Change in error (%)", range=[-7, 7], zeroline=False))
    st.write(
        "**Weather did not make any forecast more accurate.** The models were given how unusual the last three months of "
        "rainfall, temperature and soil moisture were. A point left of zero would mean weather helped. Lines show 95% "
        "intervals, and orange means weather made the forecast worse."
    )

    st.subheader("Would this test notice if weather mattered?")
    size = st.select_slider("Suppose unusually wet soil raised cases three months later by", planted["increase"], value=35,
                            format_func=lambda x: f"{x}%")
    found = planted.set_index("increase").loc[size, "found"]
    st.metric("Chance that this test would find it", f"{found:.0%}")
    st.write(
        "To check this, an effect of known size was added to the real case counts in 25 trials, and the test was run on "
        "each. It finds large effects but misses modest ones, so **the result does not show that weather is "
        "unimportant**. *Unusually wet* means one standard deviation above normal for the time of year."
    )

st.divider()
st.caption(
    "Malaria cases: Elling et al. (2025), [Malawi Malaria Incidence 2005-2023](https://doi.org/10.5281/zenodo.17161438), "
    "CC BY 4.0. Rainfall: CHIRPS, through WFP and [HDX](https://data.humdata.org/dataset/mwi-rainfall-subnational), CC BY. "
    "Temperature and soil moisture: [NASA POWER](https://power.larc.nasa.gov). District outlines: simplified from "
    "[OCHA](https://data.humdata.org/dataset/cod-ab-mwi), CC BY-IGO."
)
