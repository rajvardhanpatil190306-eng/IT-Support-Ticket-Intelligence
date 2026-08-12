import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


# ==========================================
# LOAD DATASET
# ==========================================

df = pd.read_csv("data/tickets.csv")

print("Dataset loaded successfully!")
print(f"Total tickets: {len(df)}")

print("\nCategory distribution:")
print(df["category"].value_counts())

print("\nPriority distribution:")
print(df["priority"].value_counts())


# ==========================================
# CREATE MODELS DIRECTORY
# ==========================================

os.makedirs("models", exist_ok=True)


# ==========================================
# FUNCTION TO CREATE MODEL
# ==========================================

def create_model():
    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                stop_words="english",
                ngram_range=(1, 2)
            )
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000
            )
        )
    ])


# ==========================================
# CATEGORY MODEL
# ==========================================

X = df["ticket"]
y_category = df["category"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_category,
    test_size=0.20,
    random_state=42,
    stratify=y_category
)

category_model = create_model()

print("\nTraining category model...")

category_model.fit(X_train, y_train)

category_predictions = category_model.predict(X_test)

category_accuracy = accuracy_score(
    y_test,
    category_predictions
)

print(
    f"\nCategory Model Accuracy: "
    f"{category_accuracy * 100:.2f}%"
)

print("\nCategory Classification Report:")
print(
    classification_report(
        y_test,
        category_predictions,
        zero_division=0
    )
)


# ==========================================
# SAVE CATEGORY MODEL
# ==========================================

joblib.dump(
    category_model,
    "models/category_model.pkl"
)

print("Category model saved!")


# ==========================================
# PRIORITY MODEL
# ==========================================

y_priority = df["priority"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_priority,
    test_size=0.20,
    random_state=42,
    stratify=y_priority
)

priority_model = create_model()

print("\nTraining priority model...")

priority_model.fit(X_train, y_train)

priority_predictions = priority_model.predict(X_test)

priority_accuracy = accuracy_score(
    y_test,
    priority_predictions
)

print(
    f"\nPriority Model Accuracy: "
    f"{priority_accuracy * 100:.2f}%"
)

print("\nPriority Classification Report:")
print(
    classification_report(
        y_test,
        priority_predictions,
        zero_division=0
    )
)


# ==========================================
# SAVE PRIORITY MODEL
# ==========================================

joblib.dump(
    priority_model,
    "models/priority_model.pkl"
)

print("\nPriority model saved!")

print("\n================================")
print("MODEL TRAINING COMPLETED")
print("================================")