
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


# Bug 2: scaler must be fitted only on training data

def test_scaler_fitted_on_training_rows_only():
    X = [[float(i), float(i * i)] for i in range(40)]
    y = [0] * 28 + [1] * 12

    a, b, c, d, scaler = ml_utils.split_and_scale(X, y)

    assert len(a) == 30
    assert len(b) == 10
    assert sum(d) == 3

    # Scaled training data should have mean approximately zero.
    assert round(float(a.mean(axis=0)[0]), 6) == 0.0
    assert round(float(a.mean(axis=0)[1]), 6) == 0.0

# Bug 4: confusion counts must be returned as (tn, fp, fn, tp)

def test_confusion_counts_order():
    y_true = [0, 0, 0, 0, 1, 1]
    y_pred = [0, 1, 0, 0, 0, 0]

    assert ml_utils.confusion_counts(y_true, y_pred) == (3, 1, 2, 0)

# Bug 5: precision and recall should return 0.0 when denominator is zero

def test_precision_recall_zero_denominator():
    precision, recall = ml_utils.precision_recall(
        [0, 0, 0],
        [0, 0, 0]
    )

    assert precision == 0.0
    assert recall == 0.0

# Bug 6: F1 must use the harmonic mean

def test_f1_harmonic_mean():
    assert ml_utils.f1(0.75, 0.50) == 0.6


def test_f1_zero_values():
    assert ml_utils.f1(0.0, 0.0) == 0.0

# Ticket classifier tests

def test_clean_text_lowercase_and_spaces():
    result = tickets.clean_text("  NET   NOT Working!! ")
    assert result == "net not working"

def test_clean_text_removes_special_characters():
    result = tickets.clean_text("Bill #500!! paid @ 10AM")
    assert result == "bill 500 paid 10am"

def test_build_text_model():
    model = tickets.build_text_model()

    assert "tfidf" in model.named_steps
    assert "nb" in model.named_steps

def test_ticket_model_training():
    df = pd.read_csv("data/tickets.csv")

    model, metrics, X_test, y_test = tickets.train_and_evaluate(df)

    assert len(X_test) > 0
    assert len(y_test) > 0
    assert 0 <= metrics["accuracy"] <= 1
    assert 0 <= metrics["macro_f1"] <= 1
    assert hasattr(model, "predict")

def test_predict_ticket_returns_valid_category():
    df = pd.read_csv("data/tickets.csv")
    model = tickets.build_text_model()
    model.fit(df["text"], df["category"])

    category, probability = tickets.predict_ticket(
        model,
        "Internet not working"
    )

    assert category in tickets.CATEGORIES + ["needs_human"]
    assert 0 <= probability <= 1

def test_predict_ticket_human_review():
    df = pd.read_csv("data/tickets.csv")
    model = tickets.build_text_model()
    model.fit(df["text"], df["category"])

    category, probability = tickets.predict_ticket(
        model,
        "hello",
        min_confidence=1.0
    )

    assert category == "needs_human"
    assert 0 <= probability <= 1

def test_ticket_main_without_arguments(capsys):
    result = tickets.main([])
    captured = capsys.readouterr()

    assert result == 1
    assert 'Usage: python tickets.py' in captured.err