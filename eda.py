
import pandas as pd
import matplotlib.pyplot as plt
import os

# Load cleaned dataset
df = pd.read_csv("out/cleaned_customers.csv")

os.makedirs("out", exist_ok=True)

# 1. Customer churn distribution
churn_counts = df["churned"].value_counts()

plt.figure(figsize=(6, 4))
churn_counts.plot(kind="bar")
plt.title("Customer Churn Distribution")
plt.xlabel("Churn Status")
plt.ylabel("Number of Customers")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("out/churn_distribution.png")
plt.show()

# 2. Churn by internet plan
plan_churn = pd.crosstab(df["plan"], df["churned"])

plan_churn.plot(kind="bar", figsize=(7, 4))
plt.title("Customer Churn by Plan")
plt.xlabel("Internet Plan")
plt.ylabel("Number of Customers")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("out/churn_by_plan.png")
plt.show()

# 3. Churn by area type
area_churn = pd.crosstab(df["area_type"], df["churned"])

area_churn.plot(kind="bar", figsize=(7, 4))
plt.title("Customer Churn by Area Type")
plt.xlabel("Area Type")
plt.ylabel("Number of Customers")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("out/churn_by_area.png")
plt.show()

print("EDA graphs created successfully!")
