# preprocessing.py

import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
df = pd.read_csv("dataset/veterinary_pkpd_dataset_v2_5000.csv")
print(df.head())
print(df.shape)
print(df.columns)
print(df.dtypes)
df.info()
print(df.describe())
print(df.isnull().sum())
duplicates = df.duplicated().sum()
print("Duplicate rows:", duplicates)
df = df.drop_duplicates()   
y = df["Safe_Unsafe"]
X = df.drop(columns=[
    "Safe_Unsafe",
    "Dose_Class",
    "Severity_Score"
])
print(X.shape)
print(y.shape)
categorical_features = X.select_dtypes(include=["object"]).columns.tolist()

print(categorical_features)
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
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)
print("Training set:", X_train_processed.shape)
print("Testing set:", X_test_processed.shape)

# Create folder if it doesn't exist
os.makedirs("saved_models", exist_ok=True)

# Save the fitted preprocessor
joblib.dump(preprocessor, "saved_models/preprocessor.pkl")

print("Preprocessor saved successfully!")

joblib.dump(X_train_processed, "saved_models/X_train.pkl")
joblib.dump(X_test_processed, "saved_models/X_test.pkl")
joblib.dump(y_train, "saved_models/y_train.pkl")
joblib.dump(y_test, "saved_models/y_test.pkl")

print("Processed datasets saved successfully!")