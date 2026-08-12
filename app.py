# AI-Driven Phishing Email Detection Using NLP
# Flask Application

from flask import Flask, render_template, request
import joblib
import re
import numpy as np
import nltk

from scipy.sparse import hstack, csr_matrix
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# NLTK setup
nltk.download("stopwords")

stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()

# Flask app
app = Flask(__name__)

# Load model and vectorizers
model = joblib.load("models/random_forest.pkl")
word_vectorizer = joblib.load("models/word_tfidf_vectorizer.pkl")
char_vectorizer = joblib.load("models/char_tfidf_vectorizer.pkl")

print("Random Forest Model Loaded Successfully")
print(model)

# Email preprocessing
def preprocess_email(text):

    text = str(text).lower()

    # Remove HTML, URLs, emails and numbers
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"\d+", " ", text)

    # Keep letters and spaces
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = " ".join(text.split())

    # Stopword removal and stemming
    words = []

    for word in text.split():
        if word not in stop_words:
            words.append(stemmer.stem(word))

    return " ".join(words)

# Security word groups
URGENCY_WORDS = [
    "urgent", "immediately", "now", "today", "quickly",
    "hurry", "asap", "expire", "expired", "deadline",
    "limited", "within", "24", "warning"
]

THREAT_WORDS = [
    "blocked", "block", "suspended", "suspension",
    "restricted", "restriction", "terminate", "terminated",
    "cancel", "cancellation", "failure", "failed",
    "locked", "lock", "penalty", "warning"
]

CREDENTIAL_WORDS = [
    "password", "credential", "credentials", "verify",
    "verification", "confirm", "confirmation", "login",
    "signin", "account", "identity", "authentication",
    "security"
]

FINANCIAL_WORDS = [
    "bank", "banking", "payment", "refund", "money",
    "cash", "salary", "credit", "debit", "transaction",
    "invoice", "billing", "fee", "prize", "reward", "offer"
]

ACTION_WORDS = [
    "click", "link", "submit", "provide", "send",
    "enter", "update", "activate", "download",
    "open", "verify"
]

# Extract 15 security features
def extract_security_features(text_series):

    features = []

    for text in text_series:

        text = str(text).lower()
        words = text.split()

        word_count = len(words)
        character_count = len(text)

        urgency_count = sum(text.count(w) for w in URGENCY_WORDS)
        threat_count = sum(text.count(w) for w in THREAT_WORDS)
        credential_count = sum(text.count(w) for w in CREDENTIAL_WORDS)
        financial_count = sum(text.count(w) for w in FINANCIAL_WORDS)
        action_count = sum(text.count(w) for w in ACTION_WORDS)

        password_verify = int(
            "password" in text and "verif" in text
        )

        account_verify = int(
            "account" in text and "verif" in text
        )

        urgent_action = int(
            ("urgent" in text or "immediately" in text or "today" in text)
            and
            ("click" in text or "verify" in text or "submit" in text)
        )

        financial_action = int(
            ("bank" in text or "payment" in text or
             "refund" in text or "salary" in text)
            and
            ("verify" in text or "confirm" in text or "submit" in text)
        )

        threat_action = int(
            ("blocked" in text or "suspend" in text or
             "restrict" in text or "expire" in text)
            and
            ("verify" in text or "click" in text or "confirm" in text)
        )

        digit_count = sum(c.isdigit() for c in text)

        currency_count = sum(
            text.count(symbol)
            for symbol in ["₹", "$", "€", "£"]
        )

        average_word_length = (
            character_count / max(word_count, 1)
        )

        features.append([
            word_count,
            character_count,
            urgency_count,
            threat_count,
            credential_count,
            financial_count,
            action_count,
            digit_count,
            currency_count,
            password_verify,
            account_verify,
            urgent_action,
            financial_action,
            threat_action,
            average_word_length
        ])

    return np.array(features, dtype=np.float32)

# Home page
@app.route("/")
def home():

    return render_template(
        "index.html",
        prediction=None,
        confidence=None,
        email_text=""
    )

# Prediction
@app.route("/predict", methods=["POST"])
def predict():

    original_email = request.form.get("email", "")

    if not original_email.strip():

        return render_template(
            "index.html",
            prediction="PLEASE ENTER AN EMAIL",
            confidence=0,
            email_text=original_email
        )

    # Preprocess email
    cleaned_email = preprocess_email(original_email)

    print("\nORIGINAL EMAIL")
    print(original_email)

    print("\nCLEANED EMAIL")
    print(cleaned_email)

    # Create TF-IDF features
    word_features = word_vectorizer.transform([cleaned_email])
    char_features = char_vectorizer.transform([cleaned_email])

    # Create security features
    security_features = extract_security_features(
        [cleaned_email]
    )

    security_sparse = csr_matrix(security_features)

    # Combine all features
    final_features = hstack([
        word_features,
        char_features,
        security_sparse
    ]).tocsr()

    print("\nFeature Shape:", final_features.shape)

    # Predict
    prediction = model.predict(final_features)[0]
    probability = model.predict_proba(final_features)[0]

    confidence = round(
        float(max(probability)) * 100,
        2
    )

    # Convert prediction to result
    if prediction == 1:
        result = "PHISHING EMAIL"
    else:
        result = "LEGITIMATE EMAIL"


    print("\nPrediction:", result)
    print("Confidence:", confidence, "%")


    # Display result on website
    return render_template(
        "index.html",
        prediction=result,
        confidence=confidence,
        email_text=original_email
    )

# Run application
if __name__ == "__main__":
    app.run(debug=True)