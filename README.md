# Does weather improve malaria forecasts in Malawi?

**Not in this test.** Adding unusual rainfall, temperature and soil moisture did not make forecasts of monthly malaria cases more accurate, 1, 3 or 6 months ahead. Recent cases and the time of year did help: together they cut the error 3 months ahead by 22% (95% interval 16% to 28%) compared with repeating last year's figure.

![Change in forecast error when weather is added](images/weather_effect.png)

*Points left of zero would mean weather helped. Bars are 95% intervals.*

## Why it matters

Malaria in Malawi peaks after the rains. If unusual weather gave early warning, districts could move medicines and test kits in time. The useful question is whether weather adds anything to what health teams already know: recent cases and the season.

## The dashboard

**[Open the live dashboard](https://malawi-malaria-forecasts.streamlit.app/)**

Compare forecasts with actual cases in 27 districts, see where forecasts are most reliable, and test how large a weather effect would have to be before this method noticed it.

![Map of Malawi showing which districts are hardest to forecast](images/app.png)

## What I did

- Joined 19 years of [published case counts](https://doi.org/10.5281/zenodo.17161438) for 27 districts with rainfall from CHIRPS and temperature and soil moisture from NASA.
- Checked the data first. I left out 2013 and 2014, which the authors partly estimated, and the population column, which has a break in 2018.
- Trained on data from 2015 onwards, after a change of reporting system. Every forecast, from 2019 to 2023, uses only what was known at the time.
- Chose the main comparison before running the models: a regression with and without weather, 3 months ahead.
- Planted weather effects of known size in the case counts, to see how large an effect the method can find.

## Results

Typical error. For example, 54% means a forecast was typically too high or too low by a factor of 1.54.

| Method | 1 month ahead | 3 months ahead | 6 months ahead |
| --- | --- | --- | --- |
| Last value | 37% | 84% | 132% |
| Same month last year | 74% | 74% | 74% |
| Regression | 35% | **54%** | **58%** |
| Regression + weather | 36% | 55% | 60% |
| Boosted trees | **31%** | 56% | 68% |
| Boosted trees + weather | 32% | 56% | 68% |

- **Main test:** weather changed the error by +1.3% (95% interval -1.5% to +2.8%).
- **Other fair choices agreed.** Using the real weather up to the month before, a 12-month average or a longer history gave no gain either.
- **The test cannot rule out a modest effect.** It found a planted effect that raised cases by 75% in 96% of trials, but one that raised them by 35% in only 40%.

![Share of trials in which a planted weather effect was found](images/planted_effects.png)

## Limits

Reported cases depend on clinic visits, test supplies and reporting, as well as on malaria. There are no figures for bed nets or spraying. Errors of this size are too large for setting stock levels on their own. The [study behind the data](https://doi.org/10.1038/s43856-026-01681-9) found that multi-year swings in soil moisture and malaria move together. This project asks a different question, so the two results do not conflict.

## Run it yourself

Tested with Python 3.13.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest
streamlit run app/streamlit_app.py
jupyter notebook notebooks/malawi_malaria_forecasting.ipynb
```

The data is included, so everything runs as it is. To download it again, install `requirements-data.txt` and run `python src/build_data.py`.

## Files

| Path | Contents |
| --- | --- |
| `notebooks/malawi_malaria_forecasting.ipynb` | The full analysis with explanations |
| `src/forecasting.py` | Models and evaluation |
| `src/weather_checks.py` | Other uses of the weather, and the planted effects |
| `src/build_data.py` | Downloads and joins the public data |
| `src/build_app_data.py` | Saves the results the dashboard shows |
| `app/streamlit_app.py` | The web dashboard |
| `data/` | The joined data, its sources and licences |
| `tests/` | Checks, including that no forecast uses future data |

## Licence and data credit

The code is under the [MIT licence](LICENSE). The data files keep the licences of their sources.

Malaria cases: Elling and others, CC BY 4.0. Rainfall: CHIRPS, WFP and HDX, CC BY. Temperature and soil moisture: NASA POWER. District outlines: OCHA, CC BY-IGO. See [data/README.md](data/README.md) for full credits and the changes made.
