"""Run every forecast and save the results that the web app shows. Takes about a minute."""

from pathlib import Path

import numpy as np
import pandas as pd

import forecasting as fc
import weather_checks

ROOT = Path(__file__).resolve().parents[1]


def main():
    data = fc.load_data(ROOT / "data" / "malawi_monthly.csv")
    folder = ROOT / "app" / "data"

    runs = [fc.rolling_forecasts(fc.forecasting_table(data, h)).assign(horizon=h) for h in fc.HORIZONS]
    forecasts = pd.concat(runs, ignore_index=True)
    forecasts["cases"] = np.exp(forecasts["forecast"])
    wide = forecasts.pivot(index=["district", "target", "horizon"], columns="model", values="cases")[list(fc.MODELS)]
    actual = data.set_index(["district", "month"])["cases"].rename_axis(["district", "target"])
    wide.insert(0, "Actual", actual)
    wide.round(0).astype(int).reset_index().to_csv(folder / "forecasts.csv", index=False)

    effects = [
        {"horizon": h, "method": method, **fc.error_change(run, f"{method} + weather", method)}
        for h, run in zip(fc.HORIZONS, runs)
        for method in ("Regression", "Boosted trees")
    ]
    pd.DataFrame(effects).round(2).to_csv(folder / "weather_effect.csv", index=False)
    weather_checks.planted_effects(data).round(3).to_csv(folder / "planted_effects.csv", index=False)
    print("Saved forecasts, weather effect and planted effects")


if __name__ == "__main__":
    main()
