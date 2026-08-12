import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split

from sklearn.pipeline import Pipeline

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LogisticRegression

from sklearn.naive_bayes import MultinomialNB

from sklearn.svm import LinearSVC

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)


# =====================================================
# LOAD DATA
# =====================================================

df = pd.read_csv(
    "data/tickets_1000.csv"
)

print("Dataset loaded!")

print(
    f"Total records: {len(df)}"
)


# =====================================================
# DATA
# =====================================================

X = df["ticket"]

y = df["category"]


# =====================================================
# TRAIN / TEST SPLIT
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.20,

    random_state=42,

    stratify=y
)


# =====================================================
# MODELS
# =====================================================

models = {

    "Logistic Regression":
        LogisticRegression(
            max_iter=1000
        ),

    "Naive Bayes":
        MultinomialNB(),

    "Linear SVM":
        LinearSVC(),

    "Random Forest":
        RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )
}


# =====================================================
# RESULTS
# =====================================================

results = []

best_model = None
best_f1 = 0
best_model_name = ""


# =====================================================
# TRAIN MODELS
# =====================================================

for name, classifier in models.items():

    print("\n==============================")

    print(
        f"Training {name}..."
    )

    pipeline = Pipeline([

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

            classifier
        )
    ])


    pipeline.fit(
        X_train,
        y_train
    )


    predictions = pipeline.predict(
        X_test
    )


    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        average="weighted",
        zero_division=0
    )


    print(
        f"Accuracy: {accuracy:.4f}"
    )

    print(
        f"Precision: {precision:.4f}"
    )

    print(
        f"Recall: {recall:.4f}"
    )

    print(
        f"F1 Score: {f1:.4f}"
    )


    results.append({

        "Model": name,

        "Accuracy": accuracy,

        "Precision": precision,

        "Recall": recall,

        "F1 Score": f1
    })


    # Find best model

    if f1 > best_f1:

        best_f1 = f1

        best_model = pipeline

        best_model_name = name


# =====================================================
# RESULTS TABLE
# =====================================================

results_df = pd.DataFrame(
    results
)

results_df = results_df.sort_values(
    by="F1 Score",
    ascending=False
)


print("\n\n====================================")
print("MODEL COMPARISON")
print("====================================")

print(
    results_df.to_string(
        index=False
    )
)


# =====================================================
# SAVE RESULTS
# =====================================================

os.makedirs(
    "models",
    exist_ok=True
)

results_df.to_csv(
    "models/model_comparison.csv",
    index=False
)


# =====================================================
# SAVE BEST MODEL
# =====================================================

joblib.dump(

    best_model,

    "models/best_category_model.pkl"
)


print("\n====================================")

print(
    f"BEST MODEL: {best_model_name}"
)

print(
    f"F1 Score: {best_f1:.4f}"
)

print(
    "\nBest model saved successfully!"
)

print(
    "models/best_category_model.pkl"
)

print("====================================")