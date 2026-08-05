import os
import joblib
import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ======================================================
# Create Output Folders
# ======================================================

os.makedirs("outputs/figures", exist_ok=True)
os.makedirs("outputs/reports", exist_ok=True)

# ======================================================
# Load Model
# ======================================================

print("Loading XGBoost model...")

model = joblib.load(
    "models/xgboost.pkl"
)

# ======================================================
# Load Test Data
# ======================================================

print("Loading test data...")

X_test = joblib.load(
    "outputs/saved_models/X_test_tree.pkl"
)

y_test = joblib.load(
    "outputs/saved_models/y_test.pkl"
)

# ======================================================
# Load Preprocessor
# ======================================================

print("Loading feature names...")

preprocessor = joblib.load(
    "outputs/saved_models/tree_preprocessor.pkl"
)

feature_names = preprocessor.get_feature_names_out()

# Convert numpy array to DataFrame

X_test = pd.DataFrame(
    X_test,
    columns=feature_names
)

# ======================================================
# SHAP Explainer
# ======================================================

print("Creating SHAP Explainer...")

explainer = shap.TreeExplainer(model)

print("Calculating SHAP values...")

shap_values = explainer.shap_values(X_test)

# ======================================================
# SHAP Summary Plot (Beeswarm)
# ======================================================

print("Generating SHAP Summary Plot...")

plt.figure(figsize=(10,8))

shap.summary_plot(
    shap_values,
    X_test,
    show=False
)

plt.tight_layout()

plt.savefig(
    "outputs/figures/shap_summary_beeswarm.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ======================================================
# SHAP Feature Importance
# ======================================================

print("Generating SHAP Feature Importance Plot...")

plt.figure(figsize=(10,8))

shap.summary_plot(
    shap_values,
    X_test,
    plot_type="bar",
    show=False
)

plt.tight_layout()

plt.savefig(
    "outputs/figures/shap_feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# ======================================================
# Top 10 Important Features
# ======================================================

importance = pd.DataFrame({

    "Feature": feature_names,

    "Mean_SHAP": np.abs(shap_values).mean(axis=0)

})

importance = importance.sort_values(
    by="Mean_SHAP",
    ascending=False
)

importance.head(10).to_csv(

    "outputs/reports/top10_shap_features.csv",

    index=False

)

print("\nTop 10 Important Features")

print(importance.head(10))

# ======================================================
# SHAP Dependence Plot
# ======================================================

print("\nGenerating Dependence Plot...")

shap.dependence_plot(

    "remainder__Effective_Dose",

    shap_values,

    X_test,

    show=False

)

plt.tight_layout()

plt.savefig(

    "outputs/figures/shap_dependence_plot.png",

    dpi=300,

    bbox_inches="tight"

)

plt.close()

# ======================================================
# SHAP Waterfall Plot
# ======================================================

print("Generating Local Explanation...")

explanation = shap.Explanation(

    values=shap_values[0],

    base_values=explainer.expected_value,

    data=X_test.iloc[0],

    feature_names=X_test.columns

)

plt.figure(figsize=(10,8))

shap.plots.waterfall(

    explanation,

    show=False

)

plt.savefig(

    "outputs/figures/shap_waterfall_plot.png",

    dpi=300,

    bbox_inches="tight"

)

plt.close()

# ======================================================
# Save SHAP Values
# ======================================================

joblib.dump(

    shap_values,

    "outputs/reports/shap_values.pkl"

)

print("\n" + "=" * 60)
print("SHAP ANALYSIS COMPLETED SUCCESSFULLY")
print("=" * 60)

print("\nGenerated Files:")

print("1. outputs/figures/shap_summary_beeswarm.png")
print("2. outputs/figures/shap_feature_importance.png")
print("3. outputs/figures/shap_dependence_plot.png")
print("4. outputs/figures/shap_waterfall_plot.png")
print("5. outputs/reports/top10_shap_features.csv")
print("6. outputs/reports/shap_values.pkl")