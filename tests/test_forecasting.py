"""Checks on the data, the fairness of the forecasts and the weather comparison."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import forecasting as fc
import weather_checks

DATA = fc.load_data(ROOT / "data" / "malawi_monthly.csv")
TARGET = pd.Timestamp("2020-06-01")


def test_data_is_complete():
    assert DATA["district"].nunique() == 27
    assert not DATA.duplicated(["district", "month"]).any()
    assert DATA[fc.WEATHER].notna().all().all()
    assert DATA.groupby("district")["month"].nunique().eq(43 * 12).all()
    since_2005 = DATA[DATA["month"] >= "2005-01-01"]
    assert since_2005["cases"].gt(0).all()


@pytest.mark.parametrize("horizon", fc.HORIZONS)
@pytest.mark.parametrize("name", fc.MODELS)
def test_forecasts_do_not_use_the_future(name, horizon):
    origin = TARGET - pd.DateOffset(months=horizon)
    changed = DATA.copy()
    later = changed["month"] > origin
    changed.loc[later, "cases"] *= 7
    changed.loc[later, fc.WEATHER] += 50

    def forecast(data):
        table = fc.forecasting_table(data, horizon)
        table = table[table["target"] <= TARGET]
        return fc.rolling_forecasts(table, {name: fc.MODELS[name]}, TARGET)["forecast"].to_numpy()

    before = forecast(DATA)
    assert len(before) == 27
    np.testing.assert_allclose(before, forecast(changed))


@pytest.mark.parametrize("horizon", fc.HORIZONS)
def test_columns_hold_the_right_months(horizon):
    table = fc.forecasting_table(DATA, horizon)
    row = table[(table["district"] == "Salima") & (table["target"] == TARGET)].iloc[0]
    cases = np.log(DATA[DATA["district"] == "Salima"].set_index("month")["cases"])
    origin = TARGET - pd.DateOffset(months=horizon)
    assert row["actual"] == pytest.approx(cases[TARGET])
    assert row["latest"] == pytest.approx(cases[origin])
    assert row["same_month_last_year"] == pytest.approx(cases[TARGET - pd.DateOffset(years=1)])


def test_estimated_years_are_never_used():
    changed = DATA.copy()
    changed.loc[changed["month"].dt.year.isin(fc.ESTIMATED_YEARS), "cases"] *= 100
    for horizon in fc.HORIZONS:
        a = fc.forecasting_table(DATA, horizon, "2005-01-01")
        pd.testing.assert_frame_equal(a, fc.forecasting_table(changed, horizon, "2005-01-01"))


def test_unusual_weather_is_measured_against_normal():
    unusual = fc.unusual_weather(DATA)
    normal = unusual[unusual["month"].between(*fc.NORMAL_WEATHER)]
    by_season = normal.groupby(["district", normal["month"].dt.month])[fc.WEATHER_FEATURES]
    assert by_season.mean().abs().max().max() < 1e-8
    assert by_season.std().sub(1).abs().max().max() < 1e-8


def test_equal_errors_show_no_change():
    months = pd.date_range("2019-01-01", periods=60, freq="MS")
    errors = np.random.default_rng(0).random(60)
    forecasts = pd.concat([pd.DataFrame({"target": months, "model": m, "error": errors}) for m in "ab"])
    assert fc.error_change(forecasts, "a", "b") == {"change": 0, "low": 0, "high": 0}


def test_a_very_strong_planted_effect_is_found():
    result = weather_checks.planted_effects(DATA, increases=(0, 200), years_back=(12, 20))
    assert result["found"].tolist() == [0, 1]
