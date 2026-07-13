import os
import joblib

from sklearn.tree import DecisionTreeClassifier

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

import matplotlib.pyplot as plt
X_train = joblib.load("saved_models/X_train_tree.pkl")

X_test = joblib.load("saved_models/X_test_tree.pkl")

y_train = joblib.load("saved_models/y_train.pkl")

y_test = joblib.load("saved_models/y_test.pkl")
decision_tree = DecisionTreeClassifier(

    random_state=42,

    max_depth=6,

    min_samples_split=10,

    min_samples_leaf=5
)
print("="*60)

print("Training Decision Tree")

#train
print("="*60)

decision_tree.fit(
    X_train,
    y_train
)

print("Training Completed!")

#predict
y_pred = decision_tree.predict(X_test)

y_prob = decision_tree.predict_proba(X_test)[:,1]

#Accuracy
accuracy = accuracy_score(
    y_test,
    y_pred
)

#precision
precision = precision_score(

    y_test,

    y_pred,

    average="weighted",

    zero_division=0
)

#Recall
recall = recall_score(

    y_test,

    y_pred,

    average="weighted",

    zero_division=0
)

#F1 Score
f1 = f1_score(

    y_test,

    y_pred,

    average="weighted",

    zero_division=0
)

#ROC AUC
roc = roc_auc_score(
    y_test,
    y_prob
)

#print metrics
print()

print("Accuracy :",round(accuracy*100,2),"%")

print("Precision :",round(precision,4))

print("Recall :",round(recall,4))

print("F1 :",round(f1,4))

print("ROC AUC :",round(roc,4))

#Confusion Matrix
cm = confusion_matrix(
    y_test,
    y_pred
)

print()

print(cm)

#Classification Report
print()

print(

classification_report(

y_test,

y_pred,

zero_division=0

)

)

#Save Confusion Matrix Figure
os.makedirs(
    "outputs/figures",
    exist_ok=True
)

disp = ConfusionMatrixDisplay(

    confusion_matrix=cm,

    display_labels=["Unsafe","Safe"]

)

disp.plot(cmap="Blues")

plt.title("Decision Tree Confusion Matrix")

plt.savefig(

"outputs/figures/decision_tree_confusion_matrix.png"

)

plt.close()

#Save Model
os.makedirs(
    "models",
    exist_ok=True
)

joblib.dump(

decision_tree,

"models/decision_tree.pkl"

)

#Save results
with open(

"outputs/reports/decision_tree_results.txt",

"w"

) as file:

    file.write("Decision Tree Results\n")

    file.write("="*50)

    file.write(f"\n\nAccuracy : {accuracy}")

    file.write(f"\nPrecision : {precision}")

    file.write(f"\nRecall : {recall}")

    file.write(f"\nF1 Score : {f1}")

    file.write(f"\nROC AUC : {roc}")

    file.write("\n\n")

    file.write(

classification_report(

y_test,

y_pred,

zero_division=0

)

)