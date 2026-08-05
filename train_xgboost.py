import os
import joblib
import matplotlib.pyplot as plt

from xgboost import XGBClassifier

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
X_train = joblib.load("outputs/saved_models/X_train_tree.pkl")
X_test = joblib.load("outputs/saved_models/X_test_tree.pkl")

y_train = joblib.load("outputs/saved_models/y_train.pkl")
y_test = joblib.load("outputs/saved_models/y_test.pkl")
xgb = XGBClassifier(

    random_state=42,

    eval_metric="logloss"
)

#Hyperparameter tuning using GridSearchCV
param_grid = {

    "n_estimators": [100, 200],

    "learning_rate": [0.01, 0.1],

    "max_depth": [3, 5, 7],

    "subsample": [0.8, 1.0],

    "colsample_bytree": [0.8, 1.0]

}

#GridSearchCV for hyperparameter tuning
grid_search = GridSearchCV(

    estimator=xgb,

    param_grid=param_grid,

    cv=5,

    scoring="f1_weighted",

    n_jobs=-1,

    verbose=2

)

#Train
print("="*60)
print("Running XGBoost GridSearchCV")
print("="*60)

grid_search.fit(
    X_train,
    y_train
)

#best model
best_xgb = grid_search.best_estimator_

print()

print("Best Parameters")

print(grid_search.best_params_)

#predictions
y_pred = best_xgb.predict(X_test)

y_prob = best_xgb.predict_proba(X_test)[:,1]

#evaluation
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

roc = roc_auc_score(
    y_test,
    y_prob
)
#print results
print("\nAccuracy :", round(accuracy * 100, 2), "%")
print("Precision :", round(precision, 4))
print("Recall :", round(recall, 4))
print("F1 Score :", round(f1, 4))
print("ROC AUC :", round(roc, 4))

#Save the best model
os.makedirs("models", exist_ok=True)

joblib.dump(
    best_xgb,
    "models/xgboost.pkl"
)

cm = confusion_matrix(
    y_test,
    y_pred
)

print("\nConfusion Matrix")
print(cm)

print("\nClassification Report")
print(classification_report(
    y_test,
    y_pred,
    zero_division=0
))
#Save confusion matrix
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Unsafe", "Safe"]
)

disp.plot(cmap="Blues")

plt.title("XGBoost Confusion Matrix")

plt.savefig(
    "outputs/figures/xgboost_confusion_matrix.png"  
)

plt.close()

# Save Results
os.makedirs("outputs/reports", exist_ok=True)

with open("outputs/reports/xgboost_results.txt", "w") as file:

    file.write("XGBoost Results\n")
    file.write("=" * 50)

    file.write("\n\nBest Parameters:\n")
    file.write(str(grid_search.best_params_))

    file.write(f"\n\nAccuracy : {accuracy:.4f}")
    file.write(f"\nPrecision : {precision:.4f}")
    file.write(f"\nRecall : {recall:.4f}")
    file.write(f"\nF1 Score : {f1:.4f}")
    file.write(f"\nROC AUC : {roc:.4f}")

    file.write("\n\nConfusion Matrix:\n")
    file.write(str(cm))

    file.write("\n\nClassification Report:\n")
    file.write(classification_report(
        y_test,
        y_pred,
        zero_division=0
    ))

print("\nResults saved to outputs/reports/xgboost_results.txt")