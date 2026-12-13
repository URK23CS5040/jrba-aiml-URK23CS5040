# 1. What the model does

The Customer Churn Prediction Model predicts whether a Malligai Fibernet (MFN) customer is likely to leave the broadband service. It uses customer information such as tenure, monthly fee, internet speed, service outages, support calls, late payments, internet plan and payment mode.

Four machine-learning models were compared: Dummy Classifier, Logistic Regression, Balanced Logistic Regression and Decision Tree. Balanced Logistic Regression was selected for the retention-call use case because it identifies more potential churners.

# 2. Data

The dataset contains 621 original customer records. After cleaning, 600 records were retained.

Data preprocessing included:
- Standardizing categorical values.
- Converting monthly fees into numeric values.
- Converting churn labels into binary values (Yes = 1, No = 0).
- Removing repeated customer IDs.
- Removing records with invalid tenure.
- Preserving missing average internet speed values for pipeline imputation.

The dataset contains 31 missing average-speed values. These are handled using median imputation inside the training pipeline.

Customer ID, area, area type and final bill raised were excluded from the normal prediction features. Area type was used separately for fairness evaluation.

# 3. Results

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Baseline | 0.733 | 0.000 | 0.000 | 0.000 |
| Logistic Regression | 0.800 | 0.750 | 0.375 | 0.500 |
| Balanced Logistic Regression | 0.680 | 0.429 | 0.600 | 0.500 |
| Decision Tree | 0.747 | 0.571 | 0.200 | 0.296 |
| Leakage Experiment | 0.993 | 1.000 | 0.975 | 0.987 |

The five-fold cross-validation F1-score for Balanced Logistic Regression was 0.527 ± 0.055.

Balanced Logistic Regression is recommended because it identifies 24 out of 40 actual churners, compared with 15 identified by ordinary Logistic Regression.

A retention call costs approximately ₹50, whereas losing a customer represents approximately ₹8,388 in annual revenue. Therefore, identifying more potential churners is important.

# 4. Fairness check

The fairness evaluation compared model performance across Rural and Urban customers.

| Group | Customers | Actual churn (%) | Predicted churn (%) | Recall |
|---|---:|---:|---:|---:|
| Rural | 68 | 26.5 | 36.8 | 0.500 |
| Urban | 82 | 26.8 | 37.8 | 0.682 |

Although actual churn rates are similar, the model identifies a smaller proportion of rural churners.

This difference requires further investigation. MFN should monitor model performance across customer groups and investigate possible differences in service quality or data representation.

# 5. Limitations and safe use

The dataset contains only 600 cleaned customer records, which may not represent all MFN customers. Model predictions are not guaranteed to be correct and should not be treated as confirmation that a customer will leave.

The model should only support customer-retention decisions. It must not be used to deny services, increase prices, penalize customers or make automatic decisions about customers.

Customer ID, area, area type and final bill raised must not be used as normal prediction features. The final bill experiment demonstrates data leakage: its unusually high performance does not represent a trustworthy prediction of future churn.

Human review and regular model evaluation are necessary before real-world deployment.