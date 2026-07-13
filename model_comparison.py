import os
import pandas as pd
import matplotlib.pyplot as plt

#Comparison Table
comparison = pd.DataFrame({

    "Model":[
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "XGBoost"
    ],

    "Accuracy":[
        62.7,
        94.6,
        95.1,
        97.2
    ],

    "Precision":[
        79.42,
        94.38,
        95.17,
        97.15
    ],

    "Recall":[
        62.70,
        94.60,
        95.10,
        97.20
    ],

    "F1 Score":[
        68.51,
        94.35,
        94.69,
        97.15
    ],

    "ROC AUC":[
        0.5897,
        0.9088,
        0.9896,
        0.9971
    ]

})
print(comparison)
os.makedirs("outputs/results", exist_ok=True)

comparison.to_csv(
    "outputs/results/model_comparison.csv",
    index=False
)

#Accuracy Comparison Bar Chart
plt.figure(figsize=(8,5))

plt.bar(
    comparison["Model"],
    comparison["Accuracy"]
)

plt.ylabel("Accuracy (%)")

plt.title("Model Accuracy Comparison")

plt.xticks(rotation=15)

plt.tight_layout()

plt.savefig(
    "outputs/figures/accuracy_comparison.png"
)

plt.show()

#Precision Comparison Bar Chart
plt.figure(figsize=(8,5))

plt.bar(
    comparison["Model"],
    comparison["Precision"]
)

plt.ylabel("Precision (%)")

plt.title("Precision Comparison")

plt.xticks(rotation=15)

plt.tight_layout()

plt.savefig(
    "outputs/figures/precision_comparison.png"
)

plt.show()

#Recall Comparison Bar Chart
plt.figure(figsize=(8,5))

plt.bar(
    comparison["Model"],
    comparison["Recall"]
)

plt.ylabel("Recall (%)")

plt.title("Recall Comparison")

plt.xticks(rotation=15)

plt.tight_layout()

plt.savefig(
    "outputs/figures/recall_comparison.png"
)

plt.show()

#F1 Score Comparison Bar Chart
plt.figure(figsize=(8,5))

plt.bar(
    comparison["Model"],
    comparison["F1 Score"]
)

plt.ylabel("F1 Score (%)")

plt.title("F1 Score Comparison")

plt.xticks(rotation=15)

plt.tight_layout()

plt.savefig(
    "outputs/figures/f1_comparison.png"
)

plt.show()

#ROC AUC Comparison Bar Chart
plt.figure(figsize=(8,5))

plt.bar(
    comparison["Model"],
    comparison["ROC AUC"]
)

plt.ylabel("ROC AUC")

plt.title("ROC AUC Comparison")

plt.xticks(rotation=15)

plt.tight_layout()

plt.savefig(
    "outputs/figures/roc_auc_comparison.png"
)

plt.show()

#Save Summary Figure
with open(
    "outputs/results/final_model_summary.txt",
    "w"
) as file:

    file.write("Final Model Comparison\n")

    file.write("="*60)

    file.write("\n\n")

    file.write(comparison.to_string(index=False))

    file.write("\n\n")

    file.write("Best Model : XGBoost\n")

    file.write("Accuracy : 97.2%\n")

    file.write("ROC AUC : 0.9971\n")

    file.write("\nConclusion:\n")

    file.write(
        "XGBoost achieved the highest predictive performance "
        "among all evaluated models and was selected as the "
        "final model for the ML-PK framework."
    )

print("\nComparison Completed Successfully!")
