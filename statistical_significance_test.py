import os
import pandas as pd

from scipy.stats import wilcoxon

# =====================================================
# Create output folder
# =====================================================

os.makedirs("outputs/reports", exist_ok=True)

# =====================================================
# Load accuracy results
# =====================================================

logistic = pd.read_csv(
    "outputs/reports/logistic_multiple_runs.csv"
)

decision_tree = pd.read_csv(
    "outputs/reports/decision_tree_multiple_runs.csv"
)

random_forest = pd.read_csv(
    "outputs/reports/random_forest_multiple_runs.csv"
)

xgboost = pd.read_csv(
    "outputs/reports/xgboost_multiple_runs.csv"
)

# =====================================================
# Extract accuracy columns
# =====================================================

logistic_acc = logistic["Accuracy"]

decision_tree_acc = decision_tree["Accuracy"]

random_forest_acc = random_forest["Accuracy"]

xgboost_acc = xgboost["Accuracy"]

# =====================================================
# Perform Wilcoxon Signed-Rank Tests
# =====================================================

comparisons = [
    ("XGBoost vs Logistic Regression",
     xgboost_acc,
     logistic_acc),

    ("XGBoost vs Decision Tree",
     xgboost_acc,
     decision_tree_acc),

    ("XGBoost vs Random Forest",
     xgboost_acc,
     random_forest_acc)
]

results = []

print("=" * 65)
print("Wilcoxon Signed-Rank Test")
print("=" * 65)

for name, model1, model2 in comparisons:

    statistic, p_value = wilcoxon(model1, model2)

    significant = "Yes" if p_value < 0.05 else "No"

    print(f"\n{name}")
    print(f"Statistic : {statistic:.4f}")
    print(f"P-value   : {p_value:.6f}")
    print(f"Significant (p < 0.05): {significant}")

    results.append({
        "Comparison": name,
        "Statistic": statistic,
        "P_Value": p_value,
        "Significant": significant
    })

# =====================================================
# Save CSV
# =====================================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    "outputs/reports/statistical_significance_results.csv",
    index=False
)

# =====================================================
# Save Text Report
# =====================================================

with open(
    "outputs/reports/statistical_significance_results.txt",
    "w"
) as file:

    file.write("Wilcoxon Signed-Rank Test Results\n")
    file.write("=" * 55 + "\n\n")

    for row in results:

        file.write(f"{row['Comparison']}\n")
        file.write(f"Statistic : {row['Statistic']:.4f}\n")
        file.write(f"P-value   : {row['P_Value']:.6f}\n")
        file.write(
            f"Significant (p < 0.05): {row['Significant']}\n\n"
        )

print("\nResults saved successfully.")