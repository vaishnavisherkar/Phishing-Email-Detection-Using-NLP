# AI-Driven Phishing Email Detection Using NLP
# Phase 5 - Model Training

import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)


# Load processed data
X_train = joblib.load("models/X_train.pkl")
X_test = joblib.load("models/X_test.pkl")
y_train = joblib.load("models/y_train.pkl")
y_test = joblib.load("models/y_test.pkl")

print("Training Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)


# Evaluate and save a model
def evaluate_model(model, name, model_file, results_file):

    print("\nTraining:", name)

    # Train model
    model.fit(X_train, y_train)

    # Save model
    joblib.dump(model, model_file)

    # Predict test data
    y_pred = model.predict(X_test)

    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print("\n" + name.upper())
    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1 Score  : {f1:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # Save results
    results = {
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    }

    joblib.dump(results, results_file)

    return model


# 1. Logistic Regression
logistic_model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

logistic_model = evaluate_model(
    logistic_model,
    "Logistic Regression",
    "models/logistic_regression.pkl",
    "models/logistic_results.pkl"
)


# 2. Multinomial Naive Bayes
nb_model = MultinomialNB()

nb_model = evaluate_model(
    nb_model,
    "Multinomial Naive Bayes",
    "models/naive_bayes.pkl",
    "models/naive_bayes_results.pkl"
)


# 3. Random Forest
rf_model = RandomForestClassifier(
    n_estimators=150,
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
    random_state=42,
    n_jobs=-1
)

rf_model = evaluate_model(
    rf_model,
    "Random Forest",
    "models/random_forest.pkl",
    "models/random_forest_results.pkl"
)


# Random Forest feature importance
importances = rf_model.feature_importances_
top_features = sorted(importances, reverse=True)[:20]

print("\nTop 20 Random Forest Features:")

for i, score in enumerate(top_features, start=1):
    print(f"{i}. {score:.6f}")


# 4. Neural Network
mlp_model = MLPClassifier(
    hidden_layer_sizes=(100,),
    activation="relu",
    solver="adam",
    max_iter=300,
    random_state=42
)

mlp_model = evaluate_model(
    mlp_model,
    "Neural Network",
    "models/neural_network.pkl",
    "models/neural_network_results.pkl"
)


print("\n" + "=" * 50)
print("PHASE 5 COMPLETED")
print("All 4 Models Trained Successfully!")
print("=" * 50)
