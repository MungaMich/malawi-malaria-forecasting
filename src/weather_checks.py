"""Two checks on the weather result.

1. Other fair ways to use the weather, in case the first choice was unlucky.
2. A planted effect: change the case counts so that soil moisture really does
   matter by a known amount, then see how often the method finds it.
"""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

import forecasting as fc

WITHOUT, WITH = "Regression", "Regression + weather"
MODELS = {name: fc.MODELS[name] for name in (WITHOUT, WITH)}


def weather_change(table, **options):
    return fc.error_change(fc.rolling_forecasts(table, MODELS, **options), WITH, WITHOUT)


def swap_weather(table, weather, on):
    return table.drop(columns=fc.WEATHER_FEATURES).merge(weather, on=["district", on])


def alternative_checks(data, horizons=fc.HORIZONS):
    """Change in error when weather is used in other ways."""
    unusual = fc.unusual_weather(data)

    perfect = unusual.assign(target=unusual["month"] + pd.DateOffset(months=1)).drop(columns="month")
    yearly = unusual.rename(columns={"month": "origin"})
    for name in fc.WEATHER_FEATURES:
        yearly[name] = yearly.groupby("district")[name].transform(lambda x: x.rolling(12).mean())

    rows = []
    for horizon in horizons:
        table = fc.forecasting_table(data, horizon)
        longer = fc.forecasting_table(data, horizon, first_month="2005-01-01")
        checks = {
            "Weather known in advance, up to the month before": swap_weather(table, perfect, "target"),
            "Average of the last 12 months": swap_weather(table, yearly, "origin"),
            "Learning from 2005 to 2012 as well": longer,
        }
        for name, version in checks.items():
            rows.append({"check": name, "horizon": horizon, **weather_change(version)})
    return pd.DataFrame(rows)


def _planted_change(data, unusual, years_back, strength, horizon):
    """One trial. Weather from `years_back` years earlier stands in for the real weather.

    The real weather of another period has realistic patterns but cannot have
    affected these cases, so any effect found is the planted one.
    """
    borrowed = unusual.assign(month=unusual["month"] + pd.DateOffset(years=years_back))
    cause = borrowed[["district", "month", "soil_moisture_unusual"]]
    cause = cause.assign(month=cause["month"] + pd.DateOffset(months=horizon))
    changed = data.merge(cause, on=["district", "month"], how="left")
    changed["cases"] *= np.exp(strength * changed["soil_moisture_unusual"])
    table = fc.forecasting_table(changed.drop(columns="soil_moisture_unusual"), horizon)
    return weather_change(swap_weather(table, borrowed.rename(columns={"month": "origin"}), "origin"))


def planted_effects(data, increases=(0, 10, 20, 35, 50, 75, 100), years_back=range(9, 34), horizon=3):
    """How often is a planted effect found?

    `increases` is the rise in cases, in percent, when soil moisture is one
    standard deviation above normal.
    """
    unusual = fc.unusual_weather(data)
    trials = [(increase, years) for increase in increases for years in years_back]
    results = Parallel(n_jobs=-1)(
        delayed(_planted_change)(data, unusual, years, np.log1p(increase / 100), horizon) for increase, years in trials
    )
    result = pd.DataFrame(results).assign(increase=[increase for increase, _ in trials])
    result["found"] = result["high"] < 0
    return result.groupby("increase").agg(trials=("found", "size"), found=("found", "mean"), change=("change", "mean")).reset_index()
