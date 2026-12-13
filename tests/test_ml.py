
import pandas as pd
import pytest

import ml_utils
import prep
import tickets
import train


@pytest.fixture(scope="module")
def customers():
    return prep.clean_customers(prep.load_raw("data/customers.csv"))


def test_clean_customers_row_count(customers):
    assert len(customers) == 600


def test_threshold_equal_counts_as_churn():
    assert ml_utils.apply_threshold([0.5]) == [1]


# Bug 1: encode_labels should ignore spaces and letter case

def test_encode_labels_case_and_spaces():
    result = ml_utils.encode_labels(["Yes", " no ", "YES", "No"])
    assert result == [1, 0, 1, 0]


def test_encode_labels_invalid_value():
    with pytest.raises(KeyError):
        ml_utils.encode_labels(["maybe"])
