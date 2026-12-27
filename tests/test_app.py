"""Runs the web app without a browser and checks its numbers against the forecasts."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app"
FORECASTS = pd.read_csv(APP / "data" / "forecasts.csv")


def open_app():
    return AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=30).run()


@pytest.mark.parametrize("district", ["Balaka", "Salima", "Zomba"])
@pytest.mark.parametrize("horizon", [1, 6])
def test_typical_miss_is_right(district, horizon):
    app = open_app()
    app.selectbox[0].set_value(district)
    app.selectbox[1].set_value(f"{horizon} month{'s' if horizon > 1 else ''}").run()
    assert not app.exception
    rows = FORECASTS.query("district == @district and horizon == @horizon")
    expected = np.exp(np.abs(np.log(rows["Regression"]) - np.log(rows["Actual"])).mean())
    assert app.metric[0].value == f"{expected:.2f} times"


def test_every_control_works():
    app = open_app()
    app.selectbox(key="map_horizon").set_value("6 months")
    app.radio[0].set_value("Boosted trees")
    app.select_slider[0].set_value(100).run()
    assert not app.exception
    assert app.metric[2].value == "96%"


def test_saved_files_match():
    outlines = json.loads((APP / "data" / "districts.geojson").read_text())
    assert {area["id"] for area in outlines["features"]} == set(FORECASTS["district"])
    assert len(FORECASTS) == 27 * 60 * 3
    assert (FORECASTS.drop(columns=["district", "target"]) > 0).all().all()
