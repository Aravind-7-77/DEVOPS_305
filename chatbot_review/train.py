"""Train and evaluate the intent classifier from the labeled JSON dataset."""

import json
import os

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from nlp.preprocess import clean_text

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "intents.json")
MODEL_PATH = os.path.join(BASE_DIR, "models", "intent_model.joblib")


def print_confusion_matrix(cm, labels):
    """Print a compact confusion matrix for terminal demonstrations."""
    print("\n" + "=" * 65)
    print("                CONFUSION MATRIX (Evaluation Set)")
    print("=" * 65)
    header = f"{'Actual / Pred':<18} | " + " | ".join(f"{label[:6]:>6}" for label in labels)
    print(header)
    print("-" * len(header))
    for index, label in enumerate(labels):
        row = " | ".join(f"{value:>6}" for value in cm[index])
        print(f"{label:<18} | {row}")
    print("=" * 65 + "\n")


def train_intent_model(data_path=DATA_PATH, model_path=MODEL_PATH):
    """Evaluate on a stratified split, fit on all examples, save the model, and return weighted metrics."""
    if not os.path.isfile(data_path):
        raise FileNotFoundError(f"Missing training data at: {data_path}")

    with open(data_path, "r", encoding="utf-8") as source:
        data = json.load(source)

    if not isinstance(data, list) or not data:
        raise ValueError("Intent training data must be a non-empty JSON list.")

    examples = []
    labels = []
    for item in data:
        if not isinstance(item, dict) or not item.get("intent") or not isinstance(item.get("patterns"), list):
            raise ValueError("Each intent must contain an intent name and a patterns list.")
        for pattern in item["patterns"]:
            cleaned = clean_text(str(pattern))
            if cleaned:
                examples.append(cleaned)
                labels.append(str(item["intent"]))

    unique_labels = sorted(set(labels))
    if len(unique_labels) < 2:
        raise ValueError("At least two intent categories with training examples are required.")

    for label in unique_labels:
        if labels.count(label) < 2:
            raise ValueError(f"Intent '{label}' needs at least two examples for a stratified split.")

    train_text, test_text, train_labels, test_labels = train_test_split(
        examples,
        labels,
        test_size=0.20,
        random_state=42,
        stratify=labels,
    )
    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    lowercase=True,
                    token_pattern=r"\b\w+\b",
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=5.0,
                    max_iter=1000,
                    random_state=42,
                    solver="lbfgs",
                ),
            ),
        ]
    )

    pipeline.fit(train_text, train_labels)
    predictions = pipeline.predict(test_text)
    metrics = {
        "accuracy": round(float(accuracy_score(test_labels, predictions)), 4),
    }
    precision, recall, f1_score, _ = precision_recall_fscore_support(
        test_labels,
        predictions,
        labels=unique_labels,
        average="weighted",
        zero_division=0,
    )
    metrics.update(
        {
            "precision": round(float(precision), 4),
            "recall": round(float(recall), 4),
            "f1_score": round(float(f1_score), 4),
        }
    )

    print(f"\nTEST ACCURACY: {metrics['accuracy'] * 100:.2f}%")
    print(classification_report(test_labels, predictions, labels=unique_labels, zero_division=0))
    matrix = confusion_matrix(test_labels, predictions, labels=unique_labels)
    metrics.update(
        {
            "labels": unique_labels,
            "confusion_matrix": matrix.tolist(),
            "evaluation_examples": len(test_labels),
        }
    )
    print_confusion_matrix(matrix, unique_labels)

    pipeline.fit(examples, labels)
    model_directory = os.path.dirname(model_path)
    if model_directory:
        os.makedirs(model_directory, exist_ok=True)
    temporary_path = f"{model_path}.tmp"
    joblib.dump(pipeline, temporary_path)
    os.replace(temporary_path, model_path)
    return metrics


def main():
    """Run model training from the command line."""
    print("NLP Knowledge Assistant: Training Intent Classifier (Logistic Regression)")
    metrics = train_intent_model()
    print(f"Saved model to {MODEL_PATH}")
    print(f"Weighted precision/recall/F1: {metrics['precision']}, {metrics['recall']}, {metrics['f1_score']}")


if __name__ == "__main__":
    main()
