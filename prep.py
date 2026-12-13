
import sys
import os
import pandas as pd
import matplotlib.pyplot as plt

# AI-assisted: implemented with reference to the assessment rules.

def load_raw(path):
    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False
    )


def clean_customers(raw):
    df = raw.copy()

    # R1: Remove spaces at the beginning and end of every value
    for column in df.columns:
        df[column] = df[column].str.strip()

    # R2: Standardize plan and area type
    df["plan"] = df["plan"].str.title()
    df["area_type"] = df["area_type"].str.title()

    # R3: Convert monthly fee into a whole number
    df["monthly_fee"] = (
        df["monthly_fee"]
        .str.replace("Rs", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    df["monthly_fee"] = pd.to_numeric(
        df["monthly_fee"], errors="raise"
    ).astype(int)

    # R4: Convert churn labels into 1 and 0
    df["churned"] = (
        df["churned"].str.lower()
        .map({"yes": 1, "no": 0})
    )
    df = df.dropna(subset=["churned"]).copy()
    df["churned"] = df["churned"].astype(int)

    # R5: Remove repeated customer IDs, keeping the first
    df = df.drop_duplicates(
        subset=["customer_id"], keep="first"
    ).copy()

    # R6: Keep valid tenure values (at least 1 month)
    df["tenure_months"] = pd.to_numeric(
        df["tenure_months"], errors="coerce"
    )
    df = df[
        df["tenure_months"].notna()
        & (df["tenure_months"] >= 1)
    ].copy()
    df["tenure_months"] = df["tenure_months"].astype(int)

    # R7: Convert average speed, keeping missing values
    df["avg_speed_mbps"] = pd.to_numeric(
        df["avg_speed_mbps"], errors="coerce"
    )

    # R8: Convert count columns into integers
    count_columns = [
        "outages_last_3m",
        "support_calls_last_3m",
        "late_payments_last_6m"
    ]

    for column in count_columns:
        df[column] = pd.to_numeric(
            df[column], errors="raise"
        ).astype(int)

    # Return original column order and reset index
    return df[raw.columns.tolist()].reset_index(drop=True)


def churn_rate_by(df, column):
    return (
        df.groupby(column)["churned"]
        .mean()
        .mul(100)
        .round(1)
        .sort_index()
    )


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]

    path = argv[0] if argv else "data/customers.csv"

    raw = load_raw(path)
    clean = clean_customers(raw)

    os.makedirs("out", exist_ok=True)

    # Save cleaned dataset
    clean.to_csv("out/customers_clean.csv", index=False)

    # Create two EDA charts
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    churn_rate_by(clean, "payment_mode").plot(
        kind="bar", ax=axes[0]
    )
    axes[0].set_title("Churn Rate by Payment Mode")
    axes[0].set_xlabel("Payment Mode")
    axes[0].set_ylabel("Churn Rate (%)")
    axes[0].tick_params(axis="x", rotation=0)

    churn_rate_by(
        clean, "support_calls_last_3m"
    ).plot(kind="bar", ax=axes[1])

    axes[1].set_title("Churn Rate by Support Calls")
    axes[1].set_xlabel("Support Calls in Last 3 Months")
    axes[1].set_ylabel("Churn Rate (%)")
    axes[1].tick_params(axis="x", rotation=0)

    plt.tight_layout()
    plt.savefig("out/eda.png")
    plt.close()

    # Required four output lines
    print(f"Raw rows: {len(raw)}")
    print(f"Clean rows: {len(clean)}")
    print(f"Churn rate: {clean['churned'].mean() * 100:.1f}%")
    print(
        "Missing avg_speed_mbps: "
        f"{clean['avg_speed_mbps'].isna().sum()}"
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())
