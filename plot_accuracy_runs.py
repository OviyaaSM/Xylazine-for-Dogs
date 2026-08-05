import os
import pandas as pd
import matplotlib.pyplot as plt

files = {
    "Logistic Regression": "outputs/reports/logistic_multiple_runs.csv",
    "Decision Tree": "outputs/reports/decision_tree_multiple_runs.csv",
    "Random Forest": "outputs/reports/random_forest_multiple_runs.csv",
    "XGBoost": "outputs/reports/xgboost_multiple_runs.csv"
}

plt.figure(figsize=(9,5))

for model, file in files.items():

    df = pd.read_csv(file)

    plt.plot(
        df["Random_State"],
        df["Accuracy"],
        marker="o",
        linewidth=2,
        label=model
    )

plt.xlabel("Random State")
plt.ylabel("Accuracy (%)")
plt.title("Accuracy Across 10 Experimental Runs")

plt.xticks(range(42,52))

plt.grid(True)

plt.legend()

os.makedirs("outputs/figures", exist_ok=True)

plt.tight_layout()

plt.savefig(
    "outputs/figures/accuracy_multiple_runs.png",
    dpi=300
)

plt.show()