import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
import joblib
import os
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)
X_train = joblib.load("saved_models/X_train_logistic.pkl")

X_test = joblib.load("saved_models/X_test_logistic.pkl")

y_train = joblib.load("saved_models/y_train.pkl")

y_test = joblib.load("saved_models/y_test.pkl")
logistic_model = LogisticRegression(
    random_state=42,
    max_iter=1000,
    class_weight="balanced"
)
print("=" * 60)
print("Training Logistic Regression")
print("=" * 60)

logistic_model.fit(
    X_train,
    y_train
)

print("Training Completed!")
y_pred = logistic_model.predict(X_test)

y_prob = logistic_model.predict_proba(X_test)[:,1]
accuracy = accuracy_score(
    y_test,
    y_pred
)

print()

print("Accuracy")

print(round(accuracy*100,2),"%")
precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)

print()

print("Precision")

print(round(precision,4))
recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)

print()

print("Recall")

print(round(recall,4))
f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

print()

print("F1 Score")

print(round(f1,4))
roc = roc_auc_score(
    y_test,
    y_prob
)

print()

print("ROC AUC")

print(round(roc,4))
cm = confusion_matrix(
    y_test,
    y_pred
)

print()

print("Confusion Matrix")

print(cm)
print()

os.makedirs("outputs/figures", exist_ok=True)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Unsafe", "Safe"]
)

disp.plot(cmap="Blues")

plt.title("Logistic Regression Confusion Matrix")

plt.savefig("outputs/figures/logistic_confusion_matrix.png")

plt.close()

print(classification_report(
    y_test,
    y_pred,
    zero_division=0
))
os.makedirs(
    "models",
    exist_ok=True
)

joblib.dump(
    logistic_model,
    "models/logistic_regression.pkl"
)

print()

print("Model Saved!")
with open(
    "outputs/reports/logistic_results.txt",
    "w"
) as file:

    file.write("Logistic Regression Results\n")

    file.write("="*50)

    file.write(f"\n\nAccuracy : {accuracy}")

    file.write(f"\nPrecision : {precision}")

    file.write(f"\nRecall : {recall}")

    file.write(f"\nF1 Score : {f1}")

    file.write(f"\nROC AUC : {roc}")

    file.write("\n\n")

    file.write(classification_report(
        y_test,
        y_pred,
        zero_division=0
    ))