import joblib

# Load model and preprocessor only once
model = joblib.load("models/xgboost.pkl")
preprocessor = joblib.load("saved_models/tree_preprocessor.pkl")


def predict(dataframe):
    """
    Preprocess input and return prediction + probability.
    """

    X = preprocessor.transform(dataframe)

    prediction = model.predict(X)[0]

    probability = model.predict_proba(X)[0][prediction]

    return prediction, probability