import os
import joblib
import shap
import matplotlib.pyplot as plt
import pandas as pd

#Load Model
model = joblib.load(
    "models/xgboost.pkl"
)

#Load Test Data
X_test = joblib.load(
    "saved_models/X_test_tree.pkl"
)

# Convert sparse matrix to dense array if needed
if hasattr(X_test, 'toarray'):
    X_test = X_test.toarray()

# Convert to DataFrame with column names
X_test_df = pd.DataFrame(
    X_test,
    columns=[f"Feature_{i}" for i in range(X_test.shape[1])]
)

#Create SHAP Explainer
explainer = shap.TreeExplainer(model)

#calculate SHAP values for the test set
shap_values = explainer.shap_values(X_test_df)

#create output directory for SHAP plots
os.makedirs(
    "outputs/shap",
    exist_ok=True
)

#SHAP Summary Plot
plt.figure(figsize=(10,6))

shap.summary_plot(
    shap_values,
    X_test_df,
    show=False
)

plt.savefig(
    "outputs/shap/shap_summary.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

#feature importance bar plot using SHAP values
plt.figure(figsize=(10,6))

shap.summary_plot(
    shap_values,
    X_test_df,
    plot_type="bar",
    show=False
)

plt.savefig(
    "outputs/shap/feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

#SHAP Waterfall Plot for a single sample
sample_index = 0

shap.plots.waterfall(
    explainer(
        X_test_df.values
    )[sample_index],
    show=False
)

plt.savefig(
    "outputs/shap/waterfall_plot.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

#SHAP Force Plot for a single sample
shap.initjs()

force_plot = shap.force_plot(

    explainer.expected_value,

    shap_values[0],

    X_test_df.iloc[0]

)

shap.save_html(
    "outputs/shap/force_plot.html",
    force_plot
)

#Save SHAP values to CSV
shap_df = pd.DataFrame(

    shap_values,

    columns=X_test_df.columns

)

shap_df.to_csv(

    "outputs/shap/shap_values.csv",

    index=False

)