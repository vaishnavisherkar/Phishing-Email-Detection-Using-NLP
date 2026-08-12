# ============================================================
# AI-Driven Phishing Email Detection Using NLP
# Phase 6 - Model Evaluation & Comparison
# ============================================================

import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

print("=" * 60)
print("PHASE 6 - MODEL EVALUATION")
print("=" * 60)

# ============================================================
# Load Test Dataset
# ============================================================

print("\nLoading Test Dataset...")

X_test = joblib.load("models/X_test.pkl")
y_test = joblib.load("models/y_test.pkl")

print("Test Dataset Loaded Successfully!")

# ============================================================
# Load Trained Models
# ============================================================

print("\nLoading Trained Models...")

logistic_model = joblib.load("models/logistic_regression.pkl")
naive_model = joblib.load("models/naive_bayes.pkl")
rf_model = joblib.load("models/random_forest.pkl")
mlp_model = joblib.load("models/neural_network.pkl")

print("All Models Loaded Successfully!")

# ============================================================
# Store Models in Dictionary
# ============================================================

models = {
    "Logistic Regression": logistic_model,
    "Naive Bayes": naive_model,
    "Random Forest": rf_model,
    "Neural Network": mlp_model
}

# ============================================================
# Empty List to Store Results
# ============================================================

results = []

# ============================================================
# Evaluate Each Model
# ============================================================

for name, model in models.items():

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions)
    recall = recall_score(y_test, predictions)
    f1 = f1_score(y_test, predictions)

    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1 Score  : {f1:.4f}")

    print("\nClassification Report\n")
    print(classification_report(y_test, predictions))

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    # --------------------------------------------------------
    # Confusion Matrix
    # --------------------------------------------------------

    cm = confusion_matrix(y_test, predictions)

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Legitimate", "Phishing"]
    )

    disp.plot()

    plt.title(f"{name} Confusion Matrix")

    plt.show()

# ============================================================
# Create Comparison DataFrame
# ============================================================

comparison = pd.DataFrame(results)

print("\n" + "=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

print(comparison)

# ============================================================
# Save Comparison CSV
# ============================================================

comparison.to_csv(
    "models/model_comparison.csv",
    index=False
)

print("\nComparison CSV Saved Successfully!")

# ============================================================
# Best Model
# ============================================================

best_model = comparison.sort_values(
    by="Accuracy",
    ascending=False
)

print("\nBest Performing Model\n")
print(best_model.iloc[0])

# ============================================================
# Accuracy Graph
# ============================================================

plt.figure(figsize=(8,5))

plt.bar(
    comparison["Model"],
    comparison["Accuracy"]
)

plt.title("Accuracy Comparison")

plt.xlabel("Models")

plt.ylabel("Accuracy")

plt.xticks(rotation=10)

plt.tight_layout()

plt.show()

# ============================================================
# Precision Graph
# ============================================================

plt.figure(figsize=(8,5))

plt.bar(
    comparison["Model"],
    comparison["Precision"]
)

plt.title("Precision Comparison")

plt.xlabel("Models")

plt.ylabel("Precision")

plt.xticks(rotation=10)

plt.tight_layout()

plt.show()

# ============================================================
# Recall Graph
# ============================================================

plt.figure(figsize=(8,5))

plt.bar(
    comparison["Model"],
    comparison["Recall"]
)

plt.title("Recall Comparison")

plt.xlabel("Models")

plt.ylabel("Recall")

plt.xticks(rotation=10)

plt.tight_layout()

plt.show()

# ============================================================
# F1 Score Graph
# ============================================================

plt.figure(figsize=(8,5))

plt.bar(
    comparison["Model"],
    comparison["F1 Score"]
)

plt.title("F1 Score Comparison")

plt.xlabel("Models")

plt.ylabel("F1 Score")

plt.xticks(rotation=10)

plt.tight_layout()

plt.show()

# ============================================================
# Random Forest Feature Importance
# ============================================================

print("\nGenerating Random Forest Feature Importance...")

importance = rf_model.feature_importances_

top_features = pd.Series(importance).sort_values(
    ascending=False
).head(10)

plt.figure(figsize=(8,5))

plt.bar(
    range(len(top_features)),
    top_features.values
)

plt.title("Top 10 Random Forest Feature Importances")

plt.xlabel("Feature Index")

plt.ylabel("Importance Score")

plt.tight_layout()

plt.show()

# ============================================================
# Final Summary
# ============================================================

print("\n" + "=" * 60)
print("PHASE 6 COMPLETED SUCCESSFULLY")
print("=" * 60)

print("\nGenerated Outputs")

print("✔ model_comparison.csv")

print("✔ 4 Confusion Matrices")

print("✔ Accuracy Comparison Graph")

print("✔ Precision Comparison Graph")

print("✔ Recall Comparison Graph")

print("✔ F1 Score Comparison Graph")

print("✔ Random Forest Feature Importance Graph")

print("\nProject Ready For Deployment (Phase 7)")