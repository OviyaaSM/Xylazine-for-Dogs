import os
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
df = pd.read_csv("dataset/veterinary_pkpd_dataset_v2_5000.csv")
df = df.drop(columns=["Dose_Class"])
X = df.drop(columns=[
    "Safe_Unsafe",
    "Severity_Score"
])

y = df["Safe_Unsafe"]
X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=0.2,

    random_state=42,

    stratify=y
)
numerical_features = X.select_dtypes(

    include=["int64", "float64"]

).columns.tolist()
categorical_features = X.select_dtypes(

    include=["object", "str"]

).columns.tolist()
print("Numerical Features")

print(numerical_features)

print()

print("Categorical Features")

print(categorical_features)
logistic_preprocessor = ColumnTransformer(

    transformers=[

        (

            "num",

            StandardScaler(),

            numerical_features

        ),

        (

            "cat",

            OneHotEncoder(

                handle_unknown="ignore"

            ),

            categorical_features

        )

    ]
)
tree_preprocessor = ColumnTransformer(

    transformers=[

        (

            "cat",

            OneHotEncoder(

                handle_unknown="ignore"

            ),

            categorical_features

        )

    ],

    remainder="passthrough"

)
X_train_logistic = logistic_preprocessor.fit_transform(

    X_train

)

X_test_logistic = logistic_preprocessor.transform(

    X_test
)
X_train_tree = tree_preprocessor.fit_transform(

    X_train

)

X_test_tree = tree_preprocessor.transform(

    X_test
)
print()

print("Logistic")

print(X_train_logistic.shape)

print(X_test_logistic.shape)

print()

print("Tree Models")

print(X_train_tree.shape)

print(X_test_tree.shape)
os.makedirs(

    "saved_models",

    exist_ok=True

)
joblib.dump(

    logistic_preprocessor,

    "saved_models/logistic_preprocessor.pkl"

)

joblib.dump(

    tree_preprocessor,

    "saved_models/tree_preprocessor.pkl"

)
joblib.dump(

    X_train_logistic,

    "saved_models/X_train_logistic.pkl"

)

joblib.dump(

    X_test_logistic,

    "saved_models/X_test_logistic.pkl"

)

joblib.dump(

    X_train_tree,

    "saved_models/X_train_tree.pkl"

)

joblib.dump(

    X_test_tree,

    "saved_models/X_test_tree.pkl"

)

joblib.dump(

    y_train,

    "saved_models/y_train.pkl"

)

joblib.dump(

    y_test,

    "saved_models/y_test.pkl"
)
print("\nFeature Engineering Completed Successfully!")

print("\nSaved Files:")

import os

for file in os.listdir("saved_models"):
    print(file)