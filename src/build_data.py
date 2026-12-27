"""Download the public sources and join them into data/malawi_monthly.csv.

Also writes a simplified district map for the web app. Run this only to rebuild
the files: finished copies are already in the repository. Needs two extra
packages: numcodecs, which reads NASA's compressed files, and shapely.
"""

import io
import json
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from numcodecs import get_codec
from shapely.geometry import MultiPolygon, mapping, shape
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data" / "malawi_monthly.csv"
MAP_OUTPUT = ROOT / "app" / "data" / "districts.geojson"

MALARIA = "https://zenodo.org/api/records/17161438/files/malawi_malaria_incidence_mte2025_2023-2025.csv/content"
RAINFALL = (
    "https://data.humdata.org/dataset/7ba59686-437a-4b5f-b387-c446aae335b4/resource/"
    "74894bda-6b97-4478-b6a2-a419a20ff414/download/mwi-rainfall-subnat-full.csv"
)
BOUNDARIES = (
    "https://data.humdata.org/dataset/20eb8e5b-134d-41d8-a56f-4f358f7faf16/resource/"
    "2fdb9fc7-9b8a-44d1-a8e9-b5539f34f36b/download/mwi_admin_boundaries.geojson.zip"
)
NASA_POWER = "https://nasa-power.s3.us-west-2.amazonaws.com/merra2/temporal/power_merra2_monthly_temporal_utc.zarr"
NASA_VARIABLES = {"T2M": "temperature", "GWETROOT": "soil_moisture"}

# The malaria file numbers the districts in alphabetical order. Number 10, Likoma, is not included.
DISTRICTS = {
    1: "Balaka", 2: "Blantyre", 3: "Chikwawa", 4: "Chiradzulu", 5: "Chitipa", 6: "Dedza", 7: "Dowa",
    8: "Karonga", 9: "Kasungu", 11: "Lilongwe", 12: "Machinga", 13: "Mangochi", 14: "Mchinji",
    15: "Mulanje", 16: "Mwanza", 17: "Mzimba", 18: "Neno", 19: "Nkhata Bay", 20: "Nkhotakota",
    21: "Nsanje", 22: "Ntcheu", 23: "Ntchisi", 24: "Phalombe", 25: "Rumphi", 26: "Salima",
    27: "Thyolo", 28: "Zomba",
}  # fmt: skip

# Area codes in the rainfall file. The four cities are left out: each lies inside its district.
RAINFALL_AREAS = {
    "Chitipa": 1011354, "Karonga": 1011355, "Nkhata Bay": 1011356, "Rumphi": 1011357, "Mzimba": 1011358,
    "Kasungu": 1011361, "Nkhotakota": 1011362, "Ntchisi": 1011363, "Dowa": 1011364, "Salima": 1011365,
    "Lilongwe": 1011366, "Mchinji": 1011368, "Dedza": 1011369, "Ntcheu": 1011370, "Mangochi": 1011371,
    "Machinga": 1011372, "Zomba": 1011373, "Chiradzulu": 1011374, "Mwanza": 1011375, "Neno": 1011376,
    "Thyolo": 1011377, "Mulanje": 1011378, "Phalombe": 1011379, "Chikwawa": 1011380, "Nsanje": 1011381,
    "Balaka": 1011382, "Blantyre": 1011384,
}  # fmt: skip


def fetch(url):
    with urlopen(Request(url, headers={"User-Agent": "malaria-forecasting-example/1.0"}), timeout=180) as response:
        return response.read()


def read_malaria():
    raw = pd.read_csv(io.BytesIO(fetch(MALARIA)))
    return pd.DataFrame(
        {
            "district": raw["DISTRICT"].map(DISTRICTS),
            "month": pd.to_datetime(dict(year=raw["CALYEAR"], month=raw["CALMONTH"], day=1)),
            "cases": raw["CASES"],
            "population": raw["TOTALPOP"],
            "longitude": raw["LON"],
            "latitude": raw["LAT"],
        }
    )


def read_rainfall():
    """Monthly rainfall in mm, from three ten-day totals."""
    raw = pd.read_csv(io.BytesIO(fetch(RAINFALL)), usecols=["date", "adm_id", "rfh"], parse_dates=["date"])
    raw["district"] = raw["adm_id"].map({code: name for name, code in RAINFALL_AREAS.items()})
    raw["month"] = raw["date"].dt.to_period("M").dt.to_timestamp()
    monthly = raw.groupby(["district", "month"])["rfh"].agg(["sum", "count"])
    return monthly.loc[monthly["count"] == 3, "sum"].rename("rainfall").reset_index()


def read_nasa(places):
    """Monthly values from the NASA grid cell nearest to each district's centre."""
    details = json.loads(fetch(f"{NASA_POWER}/.zmetadata"))["metadata"]

    def block(variable, *position):
        info = details[f"{variable}/.zarray"]
        data = get_codec(info["compressor"]).decode(fetch(f"{NASA_POWER}/{variable}/{'.'.join(map(str, position))}"))
        values = np.frombuffer(data, dtype=info["dtype"]).reshape(info["chunks"])
        for step in info["filters"] or []:  # NASA stores rounded, shifted numbers to save space
            values = values / step["scale"] + step["offset"]
        return values

    latitudes, longitudes = block("lat", 0), block("lon", 0)
    months = pd.date_range("1981-01-01", periods=details["T2M/.zarray"]["shape"][0], freq="MS")
    _, rows, columns = details["T2M/.zarray"]["chunks"]
    blocks, frames = {}, []
    for place in places.itertuples():
        row = int(np.abs(latitudes - place.latitude).argmin())
        column = int(np.abs(longitudes - place.longitude).argmin())
        frame = pd.DataFrame({"district": place.district, "month": months})
        for code, name in NASA_VARIABLES.items():
            key = (code, 0, row // rows, column // columns)
            if key not in blocks:
                blocks[key] = block(*key)
            frame[name] = blocks[key][:, row % rows, column % columns]
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def write_map():
    """Join each city to its district, simplify the outlines and save them."""
    archive = zipfile.ZipFile(io.BytesIO(fetch(BOUNDARIES)))
    joins = {"Nkhatabay": "Nkhata Bay", "Mzuzu City": "Mzimba"}
    pieces = {}
    for area in json.loads(archive.read("mwi_admin2.geojson"))["features"]:
        name = area["properties"]["adm2_name"]
        name = joins.get(name, name.removesuffix(" City"))
        if name in RAINFALL_AREAS:
            pieces.setdefault(name, []).append(shape(area["geometry"]).buffer(0))
    features = []
    for name, parts in sorted(pieces.items()):
        outline = unary_union(parts).simplify(0.01)
        polygons = [p for p in getattr(outline, "geoms", [outline]) if p.area > 0.001]
        # Plotly needs outlines drawn clockwise
        outline = MultiPolygon([orient(p, sign=-1) for p in polygons])
        rounded = json.loads(json.dumps(mapping(outline)), parse_float=lambda x: round(float(x), 3))
        features.append({"type": "Feature", "id": name, "properties": {}, "geometry": rounded})
    MAP_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    MAP_OUTPUT.write_text(json.dumps({"type": "FeatureCollection", "features": features}, separators=(",", ":")))
    print(f"{len(features)} district outlines, {MAP_OUTPUT.stat().st_size / 1000:.0f} KB")


def main():
    malaria = read_malaria()
    places = malaria.drop_duplicates("district")[["district", "longitude", "latitude"]]
    weather = read_rainfall().merge(read_nasa(places), on=["district", "month"])
    weather = weather[weather["month"] < "2024-01-01"]
    joined = weather.merge(malaria.drop(columns=["longitude", "latitude"]), on=["district", "month"], how="left")
    joined = joined[["district", "month", "cases", "population", "rainfall", "temperature", "soil_moisture"]]
    joined = joined.sort_values(["district", "month"])
    joined.to_csv(OUTPUT, index=False, float_format="%.3f")
    print(f"{len(joined):,} rows, {joined['district'].nunique()} districts")
    write_map()


if __name__ == "__main__":
    main()
