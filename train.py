
import os
import json
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# AI-assisted: implementation follows the assessment requirements.

# 1. Define columns
NUMERIC = [
    "tenure_months",
    "monthly_fee",
    "avg_speed_mbps",
    "outages_last_3m",
    "support_calls_last_3m",
    "late_payments_last_6m"
]

CATEGORICAL = ["plan", "payment_mode"]

FEATURES = NUMERIC + CATEGORICAL
TARGET = "churned"


# 2. Split data
def split_data(df, features=FEATURES):
    return train_test_split(
        df[features],
        df[TARGET],
        test_size=0.25,
        stratify=df[TARGET],
        random_state=42
    )


# 3. Build preprocessing and model pipeline
def build_pipeline(
    model,
    numeric=NUMERIC,
    categorical=CATEGORICAL
):
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric),
        ("categorical", categorical_pipeline, categorical)
    ])

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])


# 4. Evaluate model
def evaluate(pipe, X_test, y_test):
    pred = pipe.predict(X_test)

    return {
        "accuracy": round(accuracy_score(y_test, pred), 3),
        "precision": round(
            precision_score(y_test, pred, zero_division=0), 3
        ),
        "recall": round(
            recall_score(y_test, pred, zero_division=0), 3
        ),
        "f1": round(
            f1_score(y_test, pred, zero_division=0), 3
        ),
        "confusion": confusion_matrix(
            y_test, pred, labels=[0, 1]
        ).tolist()
    }


# 5. Fairness report
def group_report(y_true, y_pred, groups):
    data = pd.DataFrame({
        "actual": list(y_true),
        "predicted": list(y_pred),
        "group": list(groups)
    })

    rows = []

    for group in sorted(data["group"].unique()):
        subset = data[data["group"] == group]

        actual_churners = (subset["actual"] == 1).sum()
        predicted_churners = (subset["predicted"] == 1).sum()

        rows.append({
            "group": group,
            "customers": len(subset),
            "actual_churn_pct": round(
                subset["actual"].mean() * 100, 1
            ),
            "predicted_churn_pct": round(
                subset["predicted"].mean() * 100, 1
            ),
            "recall": round(
                ((subset["actual"] == 1) &
                 (subset["predicted"] == 1)).sum()
                / actual_churners, 3
            ) if actual_churners else 0.0
        })

    return pd.DataFrame(rows).set_index("group")


def main():
    # Load cleaned dataset
    df = pd.read_csv("out/customers_clean.csv")

    # Split data
    X_train, X_test, y_train, y_test = split_data(df)

    print("Training rows:", len(X_train))
    print("Testing rows:", len(X_test))

    # Define four models
    models = {
        "baseline": DummyClassifier(strategy="most_frequent"),

        "logistic": LogisticRegression(max_iter=1000),

        "logistic_balanced": LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ),

        "tree": DecisionTreeClassifier(
            max_depth=4,
            random_state=42
        )
    }

    results = {}
    trained_pipelines = {}

    # Train and evaluate four models
    for name, model in models.items():
        pipe = build_pipeline(model)
        pipe.fit(X_train, y_train)

        results[name] = evaluate(pipe, X_test, y_test)
        trained_pipelines[name] = pipe

        print(name, results[name])

    # 6. Five-fold cross-validation
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    balanced_pipe = build_pipeline(
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        )
    )

    cv_scores = cross_val_score(
        balanced_pipe,
        X_train,
        y_train,
        cv=cv,
        scoring="f1"
    )

    print(
        "\nLogistic Balanced CV F1:",
        f"{cv_scores.mean():.3f} ± {cv_scores.std():.3f}"
    )

    # 7. Leakage experiment
    leakage_categorical = CATEGORICAL + ["final_bill_raised"]
    leakage_features = NUMERIC + leakage_categorical

    X_train_leak, X_test_leak, y_train_leak, y_test_leak = (
        train_test_split(
            df[leakage_features],
            df[TARGET],
            test_size=0.25,
            stratify=df[TARGET],
            random_state=42
        )
    )

    leakage_pipe = build_pipeline(
        LogisticRegression(max_iter=1000),
        numeric=NUMERIC,
        categorical=leakage_categorical
    )

    leakage_pipe.fit(X_train_leak, y_train_leak)

    results["leakage"] = evaluate(
        leakage_pipe, X_test_leak, y_test_leak
    )

    print("\nleakage run:", results["leakage"])

    # 8. Fairness report for balanced logistic regression
    balanced_model = trained_pipelines["logistic_balanced"]
    balanced_predictions = balanced_model.predict(X_test)

    fairness = group_report(
        y_test,
        balanced_predictions,
        df.loc[X_test.index, "area_type"]
    )

    print("\nFairness Report:")
    print(fairness)

    # 9. Save all five model results
    os.makedirs("out", exist_ok=True)

    with open("out/metrics.json", "w") as file:
        json.dump(results, file, indent=4)

    print("\nMetrics saved to out/metrics.json")


if __name__ == "__main__":
    main()
