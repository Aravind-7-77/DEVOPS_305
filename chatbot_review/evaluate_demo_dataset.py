"""Train and evaluate the bundled intent and knowledge-retrieval demo datasets."""

import json
import os
import tempfile
from contextlib import redirect_stdout

import joblib
from sklearn.metrics import accuracy_score, classification_report

from nlp.preprocess import clean_text
from nlp.retrieval import KnowledgeRetriever
from train import train_intent_model

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")


def load_labeled_examples(path):
    """Load intent labels and their pattern strings from a project-format JSON file."""
    with open(path, "r", encoding="utf-8") as source:
        records = json.load(source)
    if not isinstance(records, list):
        raise ValueError(f"{os.path.basename(path)} must contain a JSON list.")

    texts = []
    labels = []
    for record in records:
        if not isinstance(record, dict) or not record.get("intent"):
            raise ValueError(f"{os.path.basename(path)} contains an invalid intent record.")
        patterns = record.get("patterns")
        if not isinstance(patterns, list):
            raise ValueError(f"Intent '{record['intent']}' must have a patterns list.")
        for pattern in patterns:
            cleaned = clean_text(str(pattern))
            if cleaned:
                texts.append(cleaned)
                labels.append(str(record["intent"]))
    if not texts:
        raise ValueError(f"{os.path.basename(path)} has no usable examples.")
    return texts, labels


def evaluate_intent_dataset():
    """Train on the demo training split and score its separately held-out test examples."""
    train_path = os.path.join(DATA_DIR, "demo_intents_train.json")
    test_path = os.path.join(DATA_DIR, "demo_intents_test.json")
    train_texts, train_labels = load_labeled_examples(train_path)
    test_texts, test_labels = load_labeled_examples(test_path)
    missing_labels = sorted(set(test_labels) - set(train_labels))
    if missing_labels:
        raise ValueError(f"Test labels are missing from training data: {', '.join(missing_labels)}")

    with tempfile.TemporaryDirectory(prefix="nlp-demo-model-") as temporary_directory:
        model_path = os.path.join(temporary_directory, "demo_intent_model.joblib")
        with open(os.devnull, "w", encoding="utf-8") as quiet_output:
            with redirect_stdout(quiet_output):
                train_intent_model(train_path, model_path)
        model = joblib.load(model_path)
        predictions = model.predict(test_texts)

    accuracy = accuracy_score(test_labels, predictions)
    print("\nHELD-OUT INTENT TEST RESULTS")
    print(f"Examples: {len(test_texts)}")
    print(f"Accuracy: {accuracy:.3f}")
    print(classification_report(test_labels, predictions, zero_division=0))
    return accuracy


def evaluate_retrieval_dataset():
    """Check the bundled retrieval questions against the current knowledge base."""
    test_path = os.path.join(DATA_DIR, "demo_retrieval_test.json")
    with open(test_path, "r", encoding="utf-8") as source:
        cases = json.load(source)
    if not isinstance(cases, list):
        raise ValueError("demo_retrieval_test.json must contain a JSON list.")

    retriever = KnowledgeRetriever()
    passed = 0
    for case in cases:
        result = retriever.retrieve(case["question"], threshold=0.30)
        matched = result["topic"] if result["is_above_threshold"] else None
        if case["expected_status"] == "matched":
            success = matched == case["expected_topic"]
        else:
            success = matched is None
        passed += int(success)
        status = "PASS" if success else "FAIL"
        print(
            f"{status}: {case['question']} -> "
            f"{matched or 'unanswered'} (similarity {result['similarity']:.3f})"
        )

    print(f"\nRETRIEVAL TEST RESULTS: {passed}/{len(cases)} passed")
    return passed, len(cases)


def main():
    """Evaluate the included intent and retrieval test datasets without replacing the app model."""
    evaluate_intent_dataset()
    passed, total = evaluate_retrieval_dataset()
    if passed != total:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
