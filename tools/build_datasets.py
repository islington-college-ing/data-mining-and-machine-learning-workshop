"""Rebuild every CSV in datasets/synthetic and datasets/sample.

Run from the repository root:  python tools/build_datasets.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from dmml.datasets import CATALOGUE, _csv_bytes, _download
from dmml.paths import SAMPLE, SYNTHETIC
from dmml.synthetic import GENERATORS

SYNTHETIC.mkdir(parents=True, exist_ok=True)
SAMPLE.mkdir(parents=True, exist_ok=True)
for name, make in GENERATORS.items():
    (SYNTHETIC / f"{name}.csv").write_bytes(_csv_bytes(make()))
    print("wrote", name)

COUNTRIES = ["Nepal", "India", "Bangladesh", "Bhutan", "Sri Lanka", "Pakistan"]
COLUMNS = [
    "country", "year", "population", "gdp", "electricity_demand", "electricity_generation",
    "hydro_electricity", "solar_electricity", "fossil_electricity", "net_elec_imports",
    "per_capita_electricity", "carbon_intensity_elec",
]  # fmt: skip
d = CATALOGUE["nepal_energy"]
raw = pd.read_csv(_download(d.url, "owid-energy-data.csv"))
energy = raw[raw.country.isin(COUNTRIES) & (raw.year >= 1990)][COLUMNS]
energy = energy.dropna(subset=["electricity_demand", "electricity_generation"], how="all")
(SAMPLE / d.filename).write_bytes(_csv_bytes(energy))
print("wrote nepal_energy", energy.shape)
