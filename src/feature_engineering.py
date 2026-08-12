# AI-Driven Phishing Email Detection Using NLP
# Phase 4 - Feature Engineering

import os
import joblib
import numpy as np
import pandas as pd

from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

# Load cleaned dataset
df = pd.read_csv("dataset/cleaned/cleaned_emails.csv")

print("Dataset Shape:", df.shape)

# Check required columns
required_columns = ["text_combined", "label"]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Required column '{column}' not found.")

# Handle missing values
df["text_combined"] = df["text_combined"].fillna("").astype(str)
df["label"] = df["label"].astype(int)

X_text = df["text_combined"]
y = df["label"]

print("Samples:", len(X_text))
print("Label Distribution:")
print(y.value_counts().sort_index())

# Train-test split
X_train_text, X_test_text, y_train, y_test = train_test_split(
    X_text,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training Samples:", len(X_train_text))
print("Testing Samples:", len(X_test_text))

# Word-level TF-IDF
word_vectorizer = TfidfVectorizer(
    max_features=6000,
    ngram_range=(1, 2),
    min_df=2,
    max_df=0.95,
    sublinear_tf=True
)

X_train_word = word_vectorizer.fit_transform(X_train_text)
X_test_word = word_vectorizer.transform(X_test_text)

print("Word TF-IDF:", X_train_word.shape)

# Character-level TF-IDF
char_vectorizer = TfidfVectorizer(
    analyzer="char",
    max_features=3000,
    ngram_range=(3, 5),
    min_df=2,
    max_df=0.95,
    sublinear_tf=True
)

X_train_char = char_vectorizer.fit_transform(X_train_text)
X_test_char = char_vectorizer.transform(X_test_text)

print("Character TF-IDF:", X_train_char.shape)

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

# Extract security features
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

        average_word_length = character_count / max(word_count, 1)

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


X_train_security = extract_security_features(X_train_text)
X_test_security = extract_security_features(X_test_text)

print("Security Features:", X_train_security.shape)

# Convert to sparse format
X_train_security = csr_matrix(X_train_security)
X_test_security = csr_matrix(X_test_security)

# Combine all features
X_train = hstack([
    X_train_word,
    X_train_char,
    X_train_security
]).tocsr()

X_test = hstack([
    X_test_word,
    X_test_char,
    X_test_security
]).tocsr()

print("Combined Training Shape:", X_train.shape)
print("Combined Testing Shape:", X_test.shape)

# Create models folder
os.makedirs("models", exist_ok=True)

# Save vectorizers
joblib.dump(
    word_vectorizer,
    "models/word_tfidf_vectorizer.pkl"
)

joblib.dump(
    char_vectorizer,
    "models/char_tfidf_vectorizer.pkl"
)

# Save training and testing data
joblib.dump(X_train, "models/X_train.pkl")
joblib.dump(X_test, "models/X_test.pkl")
joblib.dump(y_train, "models/y_train.pkl")
joblib.dump(y_test, "models/y_test.pkl")

# Save feature information
feature_info = {
    "word_features": X_train_word.shape[1],
    "character_features": X_train_char.shape[1],
    "security_features": X_train_security.shape[1],
    "total_features": X_train.shape[1]
}

joblib.dump(
    feature_info,
    "models/feature_info.pkl"
)


print("\nFeature Engineering Completed!")
print("Total Features:", X_train.shape[1])