# preprocessing_multiple_runs.py

import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer

# ==========================================================
# Load Dataset
# ==========================================================

print("=" * 60)
print("Loading Dataset")
print("=" * 60)

df = pd.read_csv("dataset/veterinary_pkpd_dataset_v2_5000.csv")

print(df.head())
print("\nShape:", df.shape)
print("\nColumns:")
print(df.columns)

print("\nData Types:")
print(df.dtypes)

print("\nDataset Info:")
df.info()

print("\nSummary Statistics:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

duplicates = df.duplicated().sum()
print("\nDuplicate Rows:", duplicates)

# Remove duplicates
df = df.drop_duplicates()

# ==========================================================
# Separate Features and Target
# ==========================================================

y = df["Safe_Unsafe"]

X = df.drop(columns=[
    "Safe_Unsafe",
    "Dose_Class"
])

print("\nFeature Shape:", X.shape)
print("Target Shape:", y.shape)

categorical_features = X.select_dtypes(include=["object"]).columns.tolist()

print("\nCategorical Features:")
print(categorical_features)

# ==========================================================
# Create folder
# ==========================================================

os.makedirs("saved_models", exist_ok=True)

# ==========================================================
# Multiple Experimental Runs
# ==========================================================

for seed in range(42, 52):

    print("\n" + "=" * 60)
    print(f"Processing Random State = {seed}")
    print("=" * 60)

    # ------------------------------------------------------
    # Train-Test Split
    # ------------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=seed,
        stratify=y,
    )

    # ------------------------------------------------------
    # Preprocessor
    # ------------------------------------------------------

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features,
            )
        ],
        remainder="passthrough",
    )

    # ------------------------------------------------------
    # Fit and Transform
    # ------------------------------------------------------

    X_train_processed = preprocessor.fit_transform(X_train)

    X_test_processed = preprocessor.transform(X_test)

    print("Training Shape :", X_train_processed.shape)
    print("Testing Shape  :", X_test_processed.shape)

    # ------------------------------------------------------
    # Save Preprocessor
    # ------------------------------------------------------

    joblib.dump(
        preprocessor,
        f"saved_models/preprocessor_{seed}.pkl"
    )

    # ------------------------------------------------------
    # Save Processed Data
    # ------------------------------------------------------

    joblib.dump(
        X_train_processed,
        f"saved_models/X_train_{seed}.pkl"
    )

    joblib.dump(
        X_test_processed,
        f"saved_models/X_test_{seed}.pkl"
    )

    joblib.dump(
        y_train,
        f"saved_models/y_train_{seed}.pkl"
    )

    joblib.dump(
        y_test,
        f"saved_models/y_test_{seed}.pkl"
    )

    print(f"Files for random_state={seed} saved successfully.")

print("\n" + "=" * 60)
print("All 10 preprocessing runs completed successfully!")
print("=" * 60)