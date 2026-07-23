import os
import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

# ======================================================
# Output folders
# ======================================================

os.makedirs("models", exist_ok=True)
os.makedirs("outputs/reports", exist_ok=True)

results = []

print("=" * 60)
print("Running Random Forest for 10 Experimental Runs")
print("=" * 60)

# ======================================================
# Loop through all random states
# ======================================================

for seed in range(42, 52):

    print(f"\nProcessing Random State = {seed}")

    X_train = joblib.load(f"saved_models/X_train_{seed}.pkl")
    X_test = joblib.load(f"saved_models/X_test_{seed}.pkl")

    y_train = joblib.load(f"saved_models/y_train_{seed}.pkl")
    y_test = joblib.load(f"saved_models/y_test_{seed}.pkl")

    # ==================================================
    # Random Forest Model
    # ==================================================

    model = RandomForestClassifier(
        random_state=42,
        n_estimators=100,
        max_depth=15,
        min_samples_split=2,
        min_samples_leaf=1,
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    y_prob = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0,
    )

    recall = recall_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0,
    )

    f1 = f1_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0,
    )

    roc = roc_auc_score(
        y_test,
        y_prob,
    )

    print(f"Accuracy : {accuracy * 100:.2f}%")

    results.append({
        "Random_State": seed,
        "Accuracy": accuracy * 100,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "ROC_AUC": roc
    })

# ======================================================
# Results DataFrame
# ======================================================

results_df = pd.DataFrame(results)

mean_accuracy = results_df["Accuracy"].mean()
std_accuracy = results_df["Accuracy"].std()

mean_precision = results_df["Precision"].mean()
mean_recall = results_df["Recall"].mean()
mean_f1 = results_df["F1_Score"].mean()
mean_roc = results_df["ROC_AUC"].mean()

print("\n" + "=" * 60)
print("FINAL RESULTS")
print("=" * 60)

print(f"Mean Accuracy          : {mean_accuracy:.2f}%")
print(f"Standard Deviation     : {std_accuracy:.2f}%")
print(f"Mean Precision         : {mean_precision:.4f}")
print(f"Mean Recall            : {mean_recall:.4f}")
print(f"Mean F1 Score          : {mean_f1:.4f}")
print(f"Mean ROC-AUC           : {mean_roc:.4f}")

# ======================================================
# Save CSV
# ======================================================

results_df.to_csv(
    "outputs/reports/random_forest_multiple_runs.csv",
    index=False,
)

# ======================================================
# Save Summary
# ======================================================

with open(
    "outputs/reports/random_forest_summary.txt",
    "w",
) as f:

    f.write("Random Forest Multiple Runs Summary\n")
    f.write("=" * 50 + "\n\n")

    f.write(f"Mean Accuracy: {mean_accuracy:.2f}%\n")
    f.write(f"Standard Deviation: {std_accuracy:.2f}%\n")
    f.write(f"Mean Precision: {mean_precision:.4f}\n")
    f.write(f"Mean Recall: {mean_recall:.4f}\n")
    f.write(f"Mean F1 Score: {mean_f1:.4f}\n")
    f.write(f"Mean ROC-AUC: {mean_roc:.4f}\n")

# ======================================================
# Save Final Model
# ======================================================

joblib.dump(
    model,
    "models/random_forest_multiple_runs.pkl",
)

print("\nResults saved successfully.")