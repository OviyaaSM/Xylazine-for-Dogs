import os
import pandas as pd
import matplotlib.pyplot as plt

files = {
    "Logistic\nRegression": "outputs/reports/logistic_multiple_runs.csv",
    "Decision\nTree": "outputs/reports/decision_tree_multiple_runs.csv",
    "Random\nForest": "outputs/reports/random_forest_multiple_runs.csv",
    "XGBoost": "outputs/reports/xgboost_multiple_runs.csv"
}

models = []
std_values = []

for model, file in files.items():

    df = pd.read_csv(file)

    models.append(model)

    std_values.append(df["Accuracy"].std())

plt.figure(figsize=(7,5))

bars = plt.bar(models, std_values)

for bar in bars:

    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width()/2,
        height + 0.02,
        f"{height:.2f}",
        ha="center"
    )

plt.ylabel("Standard Deviation (%)")
plt.title("Standard Deviation Comparison Across Models")

os.makedirs("outputs/figures", exist_ok=True)

plt.tight_layout()

plt.savefig(
    "outputs/figures/std_deviation_comparison.png",
    dpi=300
)

plt.show()