import joblib
import os

# ----------------------------
# Paths
# ----------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root
MODELS_DIR = os.path.join(BASE_DIR, "models")

# ----------------------------
# Load TF-IDF and models
# ----------------------------
tfidf = joblib.load(os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl"))
lr_model = joblib.load(os.path.join(MODELS_DIR, "logistic_regression.pkl"))
rf_model = joblib.load(os.path.join(MODELS_DIR, "random_forest.pkl"))

# ----------------------------
# Prediction function
# ----------------------------
def predict_sentiment(text, model_name="Logistic Regression"):
    """
    Predict the sentiment of a given text.

    Parameters:
    - text: str, input text
    - model_name: "Logistic Regression" or "Random Forest"

    Returns:
    - str: "Positive 😃" or "Negative 😞"
    """
    text_vec = tfidf.transform([text])

    if model_name == "Logistic Regression":
        pred = lr_model.predict(text_vec)[0]
    else:
        pred = rf_model.predict(text_vec)[0]

    return "Positive 😃" if pred == 1 else "Negative 😞"
