"""Forecast monthly malaria cases by district, and measure what weather adds.

Words used here: the "origin" is the month a forecast is made in, and the
"target" is the month being forecast. A forecast may use only what was known by
the end of its origin month. The tests in tests/ check this.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

WEATHER = ["rainfall", "temperature", "soil_moisture"]
HORIZONS = (1, 3, 6)

# The study's authors rebuilt 2013 and 2014 with the help of data from Mozambique
ESTIMATED_YEARS = [2013, 2014]
# Normal weather is worked out from years before any forecast is made
NORMAL_WEATHER = ("1981-01-01", "2014-12-01")
FIRST_TARGET = "2019-01-01"

HISTORY = ["latest", "month_before", "same_month_last_year", "last_12_months"]
SEASON = ["sin_1", "cos_1", "sin_2", "cos_2"]
WEATHER_FEATURES = [f"{name}_unusual" for name in WEATHER]


def load_data(path):
    """Read the joined file. Returns one row per district and month from 1981."""
    return pd.read_csv(path, parse_dates=["month"]).sort_values(["district", "month"]).reset_index(drop=True)


def unusual_weather(data):
    """How far the last three months were from normal, in standard deviations.

    Normal is the 1981 to 2014 average for the same district and time of year.
    """
    table = data[["district", "month"]].copy()
    season = [data["district"], data["month"].dt.month]
    is_normal_period = data["month"].between(*NORMAL_WEATHER)
    for name in WEATHER:
        recent = data.groupby("district")[name].transform(lambda x: x.rolling(3).mean())
        reference = recent.where(is_normal_period).groupby(season)
        table[f"{name}_unusual"] = (recent - reference.transform("mean")) / reference.transform("std")
    return table


def forecasting_table(data, horizon, first_month="2015-01-01"):
    """One row per district and origin month: what was known, and what happened next."""
    cases = data[["district", "month", "cases"]].dropna()
    cases = cases[(cases["month"] >= first_month) & ~cases["month"].dt.year.isin(ESTIMATED_YEARS)]
    # Put every month in the table, so that shifting never jumps across a gap
    log_cases = np.log(cases.pivot(index="month", columns="district", values="cases")).asfreq("MS")

    columns = {
        "latest": log_cases,
        "month_before": log_cases.shift(1),
        "same_month_last_year": log_cases.shift(12 - horizon),
        "last_12_months": log_cases.rolling(12).mean(),
        "actual": log_cases.shift(-horizon),
    }
    table = pd.DataFrame({name: values.unstack() for name, values in columns.items()}).reset_index()
    table = table.rename(columns={"month": "origin"})
    table["target"] = table["origin"] + pd.DateOffset(months=horizon)

    angle = 2 * np.pi * table["target"].dt.month / 12
    for wave in (1, 2):
        table[f"sin_{wave}"], table[f"cos_{wave}"] = np.sin(wave * angle), np.cos(wave * angle)
    weather = unusual_weather(data).rename(columns={"month": "origin"})
    return table.merge(weather, on=["district", "origin"], how="left").dropna().reset_index(drop=True)


# --- Models: each learns from `train` and forecasts log cases for `now` ---


def last_value(train, now):
    return now["latest"].to_numpy()


def same_month_last_year(train, now):
    return now["same_month_last_year"].to_numpy()


def regression(features):
    """Ridge regression for all districts together, with a level for each district."""

    def forecast(train, now):
        mean, spread = train[features].to_numpy().mean(axis=0), train[features].to_numpy().std(axis=0)
        districts = np.unique(train["district"])

        def design(rows):
            is_district = rows["district"].to_numpy()[:, None] == districts
            return np.hstack([(rows[features].to_numpy() - mean) / spread, is_district])

        return Ridge(alpha=1.0).fit(design(train), train["actual"]).predict(design(now))

    return forecast


def boosted_trees(features):
    """Gradient boosting, which can pick up curved effects and combinations."""

    def forecast(train, now):
        model = HistGradientBoostingRegressor(
            loss="absolute_error", learning_rate=0.05, max_iter=150, max_leaf_nodes=8, min_samples_leaf=30, random_state=0
        )
        return model.fit(train[features], train["actual"]).predict(now[features])

    return forecast


MODELS = {
    "Last value": last_value,
    "Same month last year": same_month_last_year,
    "Regression": regression(HISTORY + SEASON),
    "Regression + weather": regression(HISTORY + SEASON + WEATHER_FEATURES),
    "Boosted trees": boosted_trees(HISTORY + SEASON),
    "Boosted trees + weather": boosted_trees(HISTORY + SEASON + WEATHER_FEATURES),
}


# --- Evaluation ---


def rolling_forecasts(table, models=MODELS, first_target=FIRST_TARGET):
    """Forecast every target month in turn, refitting on what was known at its origin."""
    results = []
    for target, now in table[table["target"] >= first_target].groupby("target"):
        train = table[table["target"] <= now["origin"].iloc[0]]
        for name, model in models.items():
            results.append(now[["district", "origin", "target", "actual"]].assign(model=name, forecast=model(train, now)))
    result = pd.concat(results, ignore_index=True)
    result["error"] = (result["forecast"] - result["actual"]).abs()
    return result


def typical_error(errors):
    """Turn the average error in log cases into a percentage."""
    return (np.exp(np.mean(errors)) - 1) * 100


def error_change(forecasts, with_weather, without, block=6, draws=5000, seed=42):
    """Percentage change in error when weather is added, with a 95% interval.

    Whole blocks of six months are resampled, keeping all districts together,
    because neighbouring months and districts have related errors.
    """
    monthly = forecasts.pivot_table(index="target", columns="model", values="error")
    a, b = monthly[with_weather].to_numpy(), monthly[without].to_numpy()
    size = len(a)
    starts = np.random.default_rng(seed).integers(0, size - block + 1, (draws, -(-size // block)))
    index = (starts[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :size]
    low, high = np.percentile(a[index].mean(axis=1) / b[index].mean(axis=1) - 1, [2.5, 97.5])
    return {"change": (a.mean() / b.mean() - 1) * 100, "low": low * 100, "high": high * 100}
