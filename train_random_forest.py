import os
import joblib
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)
X_train = joblib.load("saved_models/X_train_tree.pkl")
X_test = joblib.load("saved_models/X_test_tree.pkl")

y_train = joblib.load("saved_models/y_train.pkl")
y_test = joblib.load("saved_models/y_test.pkl")
rf = RandomForestClassifier(
    random_state=42
)
param_grid = {

    "n_estimators": [100, 200],

    "max_depth": [5, 10, 15],

    "min_samples_split": [2, 5],

    "min_samples_leaf": [1, 2]
}
grid_search = GridSearchCV(

    estimator=rf,

    param_grid=param_grid,

    cv=5,

    scoring="f1_weighted",

    n_jobs=-1,

    verbose=2
)

#train
print("=" * 60)
print("Running GridSearchCV...")
print("=" * 60)

grid_search.fit(X_train, y_train)
print("\nBest Parameters:")

print(grid_search.best_params_)

best_rf = grid_search.best_estimator_

#predictions
y_pred = best_rf.predict(X_test)

y_prob = best_rf.predict_proba(X_test)[:,1]

#Evaluation
accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    average="weighted",
    zero_division=0
)

roc = roc_auc_score(y_test, y_prob)

#Print Results
print("\nAccuracy :", round(accuracy*100,2), "%")
print("Precision :", round(precision,4))
print("Recall :", round(recall,4))
print("F1 Score :", round(f1,4))
print("ROC AUC :", round(roc,4))

print("\nConfusion Matrix")

cm = confusion_matrix(y_test, y_pred)

print(cm)

print("\nClassification Report")

print(classification_report(
    y_test,
    y_pred,
    zero_division=0
))

#save model
os.makedirs("models", exist_ok=True)

joblib.dump(
    best_rf,
    "models/random_forest.pkl"
)
#Save confusion matrix figure
os.makedirs("outputs/figures", exist_ok=True)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Unsafe", "Safe"]
)

disp.plot(cmap="Blues")

plt.title("Random Forest Confusion Matrix")

plt.savefig(
    "outputs/figures/random_forest_confusion_matrix.png"
)

plt.close()

#Save results
os.makedirs("outputs/reports", exist_ok=True)

with open(
    "outputs/reports/random_forest_results.txt",
    "w"
) as file:

    file.write("Random Forest Results\n")
    file.write("=" * 50)

    file.write(f"\n\nBest Parameters: {grid_search.best_params_}")

    file.write(f"\nAccuracy: {accuracy:.4f}")
    file.write(f"\nPrecision: {precision:.4f}")
    file.write(f"\nRecall: {recall:.4f}")
    file.write(f"\nF1 Score: {f1:.4f}")
    file.write(f"\nROC AUC: {roc:.4f}")

    file.write("\n\n")
    file.write(classification_report(
        y_test,
        y_pred,
        zero_division=0
    ))
    