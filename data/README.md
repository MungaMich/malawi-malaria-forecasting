# Data

`malawi_monthly.csv` has one row per district and month: 27 districts, January 1981 to December 2023. Malaria cases start in January 2005. Earlier rows hold weather only, which is used to work out what is normal.

| Column | Meaning |
| --- | --- |
| district | District name. Likoma, a small island district, is not in the malaria file |
| month | First day of the month |
| cases | Reported outpatient malaria cases, all ages. **2013 and 2014 are partly estimated by the authors** |
| population | Population from the malaria file. Not used: Lilongwe drops from 2.7 million to 1.0 million in 2018 |
| rainfall | Total for the month, in mm, averaged over the district |
| temperature | Average air temperature 2 metres above ground, in °C |
| soil_moisture | Wetness of the root zone, from 0 (dry) to 1 (saturated) |

## Sources

- **Malaria cases:** Elling, M. T. and others (2025), [Malawi Malaria Incidence 2005-2023](https://doi.org/10.5281/zenodo.17161438), CC BY 4.0. Described in [Tropical oceans drive variability in soil moisture and malaria in Malawi](https://doi.org/10.1038/s43856-026-01681-9), Communications Medicine (2026).
- **Rainfall:** CHIRPS version 2, Climate Hazards Center, UC Santa Barbara, summed by district by WFP and shared on [HDX](https://data.humdata.org/dataset/mwi-rainfall-subnational), CC BY.
- **Temperature and soil moisture:** [NASA POWER](https://power.larc.nasa.gov), from the MERRA-2 reanalysis. Each district uses the grid cell nearest its centre.
- **District outlines** (`app/data/districts.geojson`): [OCHA](https://data.humdata.org/dataset/cod-ab-mwi), CC BY-IGO, simplified, with cities joined to their districts.

## Changes made

Districts were given names in place of numbers, the sources were joined by district and month, and ten-day rainfall was summed to months. No malaria figure was changed. `src/build_data.py` repeats every step.
