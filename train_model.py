"""
train_model.py
---------------
This is the ML training pipeline. Run this file once (and again any time
you edit data/intents.json) to (re)train the chatbot's brain.

What it does, step by step:
 1. Load data/intents.json and turn it into a flat table (question -> intent)
 2. Save that table as data/training_data.csv (this IS our dataset)
 3. Clean/preprocess every question using utils/preprocessing.py
 4. Convert text into numeric TF-IDF vectors
 5. Split into train/test sets
 6. Train 3 different classifiers: Naive Bayes, Logistic Regression, Linear SVM
 7. Evaluate all 3 on the test set (accuracy, precision, recall, F1)
 8. Pick the best model and save it + the vectorizer to /models

Depends on: data/intents.json, utils/preprocessing.py
Produces:   data/training_data.csv, models/intent_model.pkl,
            models/tfidf_vectorizer.pkl, models/label_encoder.pkl
"""

import json
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    classification_report, confusion_matrix
)

from utils.preprocessing import preprocess_text

DATA_JSON = "data/intents.json"
DATA_CSV = "data/training_data.csv"
MODEL_PATH = "models/intent_model.pkl"
VECTORIZER_PATH = "models/tfidf_vectorizer.pkl"
ENCODER_PATH = "models/label_encoder.pkl"


def build_dataset():
    """
    Reads intents.json and 'unpacks' it into a flat CSV with two columns:
    text (a student question) and intent (the correct label for it).

    This is the standard shape a supervised ML classifier expects:
    one row per training example, with X (features) and y (label).
    """
    with open(DATA_JSON, "r") as f:
        data = json.load(f)

    rows = []
    for intent in data["intents"]:
        tag = intent["tag"]
        for pattern in intent["patterns"]:
            rows.append({"text": pattern, "intent": tag})

    df = pd.DataFrame(rows)
    df.to_csv(DATA_CSV, index=False)
    print(f"Dataset built: {len(df)} examples across {df['intent'].nunique()} intents")
    print(df["intent"].value_counts())
    return df


def train_and_compare():
    df = build_dataset()

    # --- NLP preprocessing ---
    # Apply our full cleaning pipeline to every question in the dataset.
    df["clean_text"] = df["text"].apply(preprocess_text)

    # --- Encode labels ---
    # ML models need numbers, not text, for the target (y). LabelEncoder
    # converts intent names like "fee_query" into integers like 3.
    encoder = LabelEncoder()
    y = encoder.fit_transform(df["intent"])

    # --- TF-IDF feature extraction ---
    # TfidfVectorizer turns each cleaned sentence into a vector of numbers.
    # - TF (Term Frequency): how often a word appears in THIS question
    # - IDF (Inverse Document Frequency): how RARE that word is across
    #   ALL questions. Common words (low IDF) get down-weighted,
    #   distinguishing words (high IDF) get boosted.
    # ngram_range=(1,2) also captures 2-word phrases like "fee deadline",
    # which carry more meaning than either word alone.
    vectorizer = TfidfVectorizer(ngram_range=(1, 1), min_df=1)
    X = vectorizer.fit_transform(df["clean_text"])

    # --- Train/test split ---
    # We hold out 20% of the data purely for evaluation, so we test the
    # model on questions it did NOT see while training. stratify=y keeps
    # the proportion of each intent similar in both splits.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # --- Define candidate models ---
    models = {
        "Multinomial Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Linear SVM (LinearSVC)": LinearSVC(),
    }

    results = {}
    trained_models = {}

    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)

    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        acc = accuracy_score(y_test, preds)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, preds, average="weighted", zero_division=0
        )

        results[name] = {"accuracy": acc, "precision": precision, "recall": recall, "f1": f1}
        trained_models[name] = model

        print(f"\n--- {name} ---")
        print(f"Accuracy : {acc:.3f}")
        print(f"Precision: {precision:.3f}")
        print(f"Recall   : {recall:.3f}")
        print(f"F1-score : {f1:.3f}")
        print(classification_report(
            y_test, preds, target_names=encoder.classes_, zero_division=0
        ))

    # --- Select the best model based on F1-score ---
    # F1 balances precision and recall, which is a fairer single number
    # than accuracy alone when some intents have fewer examples than others.
    best_name = max(results, key=lambda n: results[n]["f1"])
    best_model = trained_models[best_name]

    print("=" * 60)
    print(f"BEST MODEL SELECTED: {best_name} (F1 = {results[best_name]['f1']:.3f})")
    print("=" * 60)

    # --- Save everything the chatbot needs at runtime ---
    # We save 3 objects because prediction needs ALL of them:
    #   vectorizer -> turns new text into the same numeric format
    #   model      -> makes the actual prediction
    #   encoder    -> turns the predicted number back into an intent name
    joblib.dump(best_model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    joblib.dump(encoder, ENCODER_PATH)
    print(f"\nSaved model to {MODEL_PATH}")
    print(f"Saved vectorizer to {VECTORIZER_PATH}")
    print(f"Saved label encoder to {ENCODER_PATH}")

    return best_name, results


if __name__ == "__main__":
    train_and_compare()
