import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


# Load dataset
df = pd.read_csv("data/tickets_1000.csv")

print("Dataset loaded!")
print("Total tickets:", len(df))


# Create models folder
os.makedirs("models", exist_ok=True)


# ==========================================
# PRIORITY MODEL
# ==========================================

X = df["ticket"]
y = df["priority"]


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


priority_model = Pipeline([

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


print("\nTraining priority model...")

priority_model.fit(
    X_train,
    y_train
)


# Save model
joblib.dump(
    priority_model,
    "models/priority_model.pkl"
)


print("\nPriority model trained successfully!")

print(
    "Saved as: models/priority_model.pkl"
)