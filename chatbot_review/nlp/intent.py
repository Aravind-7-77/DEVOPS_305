"""
Intent Classification Module (nlp/intent.py)
--------------------------------------------
Implements supervised Machine Learning intent classification:
1. Vectorizes input text using scikit-learn's TfidfVectorizer (word n-grams)
2. Predicts intent probabilities using LogisticRegression
3. Returns predicted intent, confidence score, and top-3 ranked intent probabilities

Intent Classes:
- greeting
- small_talk
- domain_question
- follow_up
- memory_query
- goodbye

Why Logistic Regression + TF-IDF for Students:
Logistic Regression provides a transparent, probabilistic classification boundary
(via Softmax/Sigmoid) without requiring heavy neural networks or GPUs. It is mathematically
sound, blazing fast for real-time inference, and easily explained in college reviews.
"""

import json
import os
import re
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .preprocess import clean_text

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "intent_model.joblib")
INTENTS_PATH = os.path.join(BASE_DIR, "data", "intents.json")

# In-memory cached model pipeline
_intent_pipeline = None


def train_intent_model(save_path: str = MODEL_PATH):
    """
    Trains a Logistic Regression + TF-IDF pipeline using data/intents.json
    and persists it using joblib.
    """
    with open(INTENTS_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    X = []
    y = []
    for item in data:
        intent = item["intent"]
        for pattern in item["patterns"]:
            cleaned = clean_text(pattern)
            if cleaned:
                X.append(cleaned)
                y.append(intent)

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

    pipeline.fit(X, y)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    joblib.dump(pipeline, save_path)
    return pipeline


def load_intent_model():
    """
    Loads the serialized intent classification pipeline.
    If not yet trained on disk, trains it on-the-fly and caches it.
    """
    global _intent_pipeline
    if _intent_pipeline is not None:
        return _intent_pipeline

    if os.path.exists(MODEL_PATH):
        try:
            _intent_pipeline = joblib.load(MODEL_PATH)
            return _intent_pipeline
        except Exception:
            pass

    # Fallback to train if file missing or corrupt
    _intent_pipeline = train_intent_model(MODEL_PATH)
    return _intent_pipeline


def reload_intent_model(model_path: str = MODEL_PATH):
    """Reload the successfully trained model so new examples take effect immediately."""
    global _intent_pipeline
    _intent_pipeline = joblib.load(model_path)
    return _intent_pipeline


def extract_user_name(text: str) -> str | None:
    """
    Extracts a user's declared name from patterns like:
    - 'my name is John'
    - 'i am Alex'
    - 'call me Priya'
    """
    if not text:
        return None
    patterns = [
        r"\b(?:my name is|i am called|call me|myself)\s+([A-Za-z]+)",
        r"\bi am\s+([A-Za-z]+)(?:\s|$)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            candidate = match.group(1).strip().capitalize()
            # Ignore false-positive words like 'ready', 'sorry', 'curious', etc.
            false_positives = {"Ready", "Sorry", "Curious", "Asking", "Fine", "Good", "Here", "Back", "Student", "Testing"}
            if candidate not in false_positives:
                return candidate
    return None


def predict_intent(text: str) -> dict:
    """
    Predicts the intent for a user message string.
    Returns:
      {
        "intent": str,
        "confidence": float,
        "top_3": list[dict(intent=..., confidence=...)]
      }
    """
    cleaned = clean_text(text)
    if not cleaned:
        return {
            "intent": "small_talk",
            "confidence": 0.0,
            "top_3": [{"intent": "small_talk", "confidence": 0.0}],
        }

    pipeline = load_intent_model()
    classes = list(pipeline.classes_)

    # Get class probabilities
    proba = pipeline.predict_proba([cleaned])[0]

    # Rank classes by probability descending
    ranked = sorted(zip(classes, proba), key=lambda x: x[1], reverse=True)

    best_intent, best_conf = ranked[0]
    top_3 = [
        {"intent": intent, "confidence": round(float(conf), 4)}
        for intent, conf in ranked[:3]
    ]

    return {
        "intent": best_intent,
        "confidence": round(float(best_conf), 4),
        "top_3": top_3,
    }
