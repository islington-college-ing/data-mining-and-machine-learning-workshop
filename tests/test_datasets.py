"""The CSV files must match the code that claims to have made them."""

import pandas as pd
import pytest

from dmml.datasets import CATALOGUE, _csv_bytes, baskets, load, mnist_small
from dmml.paths import SYNTHETIC
from dmml.synthetic import GENERATORS

TARGETS = {
    "nepal_loans": "default",
    "nepal_students": "dropped_out",
    "wallet_transactions": "is_fraud",
    "hotel_bookings": "cancelled",
    "hydropower_sensors": "failure_within_7d",
}


@pytest.mark.parametrize("name", GENERATORS)
def test_csv_is_reproducible(name):
    fresh = pd.read_csv(__import__("io").BytesIO(_csv_bytes(GENERATORS[name]())), keep_default_na=False, na_values=[""])
    pd.testing.assert_frame_equal(load(name), fresh, check_exact=False, rtol=1e-9)
    assert (SYNTHETIC / f"{name}.csv").exists()


@pytest.mark.parametrize(("name", "target"), TARGETS.items())
def test_targets_are_binary(name, target):
    assert set(load(name)[target]) == {0, 1}


def test_every_synthetic_dataset_is_catalogued():
    assert {k for k, d in CATALOGUE.items() if d.kind == "synthetic"} == set(GENERATORS)


def test_other_loaders():
    assert "Nepal" in set(load("nepal_energy").country)
    assert len(baskets()) == 3000
    a, b, c, d = mnist_small()
    assert a.shape == (4000, 28, 28) and len(b) == len(d) == 1000 and a.max() <= 1


def test_unknown_name_is_explained():
    with pytest.raises(KeyError, match="Choose from"):
        load("nope")
