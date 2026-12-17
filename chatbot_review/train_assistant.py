"""Admin operations for knowledge-base editing and intent-model retraining."""

import json
import os
import tempfile
import threading
import uuid
from datetime import datetime

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from nlp.pipeline import reload_knowledge_base
from nlp.retrieval import KnowledgeRetriever, set_retriever
from nlp.preprocess import clean_text
from train import train_intent_model

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
KB_PATH = os.path.join(DATA_DIR, "knowledge_base.json")
INTENTS_PATH = os.path.join(DATA_DIR, "intents.json")
TRAINING_STATE_PATH = os.path.join(DATA_DIR, "training_state.json")
MODEL_PATH = os.path.join(BASE_DIR, "models", "intent_model.joblib")
STATE_LOCK = threading.RLock()
SAMPLE_UNANSWERED_QUESTIONS = (
    "Why does the moon change shape?",
    "How do I make fluffy pancakes?",
    "What is the best way to grow tomatoes at home?",
    "Why do leaves change color in autumn?",
    "What should I pack for a weekend hike?",
)


class ConflictError(ValueError):
    """Indicate that a submitted value conflicts with existing project data."""


class NotFoundError(ValueError):
    """Indicate that the requested entry or intent does not exist."""


def _read_json(path, default=None):
    """Read a JSON file and raise a useful error if it is unreadable or malformed."""
    if not os.path.exists(path):
        if default is not None:
            return default
        raise ValueError(f"Required data file is missing: {os.path.basename(path)}")
    try:
        with open(path, "r", encoding="utf-8") as source:
            return json.load(source)
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read {os.path.basename(path)}: {error}") from error


def _write_json_atomic(path, payload):
    """Replace a JSON file atomically after its complete new content is written."""
    directory = os.path.dirname(path)
    os.makedirs(directory, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=directory,
            prefix=".train-assistant-",
            suffix=".tmp",
            delete=False,
        ) as destination:
            temporary_path = destination.name
            json.dump(payload, destination, ensure_ascii=False, indent=2)
            destination.flush()
            os.fsync(destination.fileno())
        os.replace(temporary_path, path)
    except OSError as error:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)
        raise ValueError(f"Could not update {os.path.basename(path)}: {error}") from error


def _read_training_state():
    """Read persistent training metrics and dismissed questions."""
    data = _read_json(
        TRAINING_STATE_PATH,
        {"last_training": None, "dismissed_questions": []},
    )
    if not isinstance(data, dict):
        raise ValueError("Training state must be a JSON object.")
    dismissed = data.get("dismissed_questions", [])
    if not isinstance(dismissed, list):
        raise ValueError("Dismissed questions must be stored as a JSON list.")
    return {
        "last_training": data.get("last_training"),
        "dismissed_questions": dismissed,
    }


def _save_training_state(state):
    """Persist training state without dropping other stored state fields."""
    with STATE_LOCK:
        current = _read_training_state()
        current.update(state)
        _write_json_atomic(TRAINING_STATE_PATH, current)


def _load_raw_knowledge_base():
    """Load and validate the knowledge-base JSON structure."""
    entries = _read_json(KB_PATH)
    if not isinstance(entries, list):
        raise ValueError("Knowledge base must be a JSON list.")
    if any(not isinstance(entry, dict) for entry in entries):
        raise ValueError("Each knowledge-base entry must be a JSON object.")
    return entries


def load_knowledge_base():
    """Return knowledge-base entries with stable IDs, including for legacy records."""
    with STATE_LOCK:
        entries = _load_raw_knowledge_base()
        result = []
        for entry in entries:
            item = dict(entry)
            stable_seed = str(item.get("topic", "legacy-entry")).strip().lower()
            item["id"] = str(
                item.get("id")
                or uuid.uuid5(uuid.NAMESPACE_URL, f"nlp-knowledge-base:{stable_seed}")
            )
            result.append(item)
        return result


def _save_knowledge_base(entries):
    """Build a fresh index, atomically save entries, and switch the live app to it."""
    payload = []
    for entry in entries:
        item = dict(entry)
        if not item.get("id"):
            item["id"] = str(uuid.uuid4())
        payload.append(item)

    directory = os.path.dirname(KB_PATH)
    os.makedirs(directory, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=directory,
            prefix=".knowledge-base-",
            suffix=".json",
            delete=False,
        ) as destination:
            temporary_path = destination.name
            json.dump(payload, destination, ensure_ascii=False, indent=2)
            destination.flush()
            os.fsync(destination.fileno())

        new_index = KnowledgeRetriever(temporary_path)
        os.replace(temporary_path, KB_PATH)
        set_retriever(new_index)
        reload_knowledge_base()
    except (OSError, ValueError) as error:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)
        raise ValueError(f"Could not save or reload the knowledge base: {error}") from error


def normalize_question_variations(raw_variations):
    """Convert a list or multiline field into trimmed question strings."""
    if isinstance(raw_variations, str):
        values = raw_variations.strip().splitlines()
    elif isinstance(raw_variations, list):
        values = raw_variations
    else:
        values = []
    return [str(value).strip() for value in values]


def find_conflicting_topic(topic_name, question_variations, entries=None):
    """Find a different topic with a question cosine similarity of at least 0.85."""
    entries = _load_raw_knowledge_base() if entries is None else entries
    topic_by_question = []
    corpus = []
    for entry in entries:
        existing_topic = str(entry.get("topic", "")).strip()
        if existing_topic.lower() == str(topic_name).strip().lower():
            continue
        questions = [existing_topic] + list(entry.get("questions", []))
        for question in questions:
            normalized = clean_text(str(question))
            if normalized:
                corpus.append(normalized)
                topic_by_question.append(existing_topic)
    if not corpus:
        return None

    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
    matrix = vectorizer.fit_transform(corpus)
    for question in question_variations:
        normalized = clean_text(question)
        if not normalized:
            continue
        scores = cosine_similarity(vectorizer.transform([normalized]), matrix).flatten()
        if len(scores):
            best_index = int(scores.argmax())
            if scores[best_index] >= 0.85:
                return topic_by_question[best_index]
    return None


def validate_entry_payload(data, existing_entry=None, entries=None):
    """Validate and normalize a knowledge-base form submission."""
    if not isinstance(data, dict):
        raise ValueError("Invalid entry payload.")
    topic = str(data.get("topic", "")).strip()
    if not topic:
        raise ValueError("Topic is required.")

    entries = _load_raw_knowledge_base() if entries is None else entries
    for entry in entries:
        if existing_entry and str(entry.get("id", "")) == str(existing_entry.get("id", "")):
            continue
        if str(entry.get("topic", "")).strip().lower() == topic.lower():
            raise ConflictError(f"Topic '{topic}' already exists.")

    questions = normalize_question_variations(data.get("question_variations", []))
    if any(not question for question in questions):
        raise ValueError("Question variations cannot contain empty lines.")
    if len(questions) < 3:
        raise ValueError("At least 3 question variations are required.")
    if any(len(question) < 5 for question in questions):
        raise ValueError("Each question variation must be at least 5 characters long.")

    answer = str(data.get("answer", "")).strip()
    if len(answer) < 20:
        raise ValueError("Answer must be at least 20 characters long.")
    example = str(data.get("example", "")).strip()
    related_topic = str(data.get("related_topic", "")).strip()
    if not example:
        raise ValueError("Example is required.")
    if not related_topic:
        raise ValueError("Related topic is required.")
    existing_topics = {str(entry.get("topic", "")).strip() for entry in entries}
    if related_topic not in existing_topics:
        raise ValueError("Related topic must be selected from the existing topics.")

    conflict = find_conflicting_topic(topic, questions, entries)
    if conflict:
        raise ConflictError(f"A question variation conflicts with existing topic '{conflict}'.")

    return {
        "id": str(
            (existing_entry or {}).get("id")
            or uuid.uuid5(uuid.NAMESPACE_URL, f"nlp-knowledge-base:{topic.lower()}")
        ),
        "topic": topic,
        "questions": questions,
        "answer": answer,
        "example": example,
        "related_topic": related_topic,
    }


def add_knowledge_entry(data):
    """Validate and add a knowledge-base entry without retraining the intent model."""
    with STATE_LOCK:
        entries = load_knowledge_base()
        entry = validate_entry_payload(data, entries=entries)
        entries.append(entry)
        _save_knowledge_base(entries)
        return entry


def edit_knowledge_entry(entry_id, data):
    """Validate and update an existing entry while keeping its stable ID."""
    with STATE_LOCK:
        entries = load_knowledge_base()
        current = next((entry for entry in entries if entry["id"] == str(entry_id)), None)
        if current is None:
            raise NotFoundError("Knowledge-base entry not found.")
        updated = validate_entry_payload(data, existing_entry=current, entries=entries)
        entries = [updated if entry["id"] == str(entry_id) else entry for entry in entries]
        _save_knowledge_base(entries)
        return updated


def delete_knowledge_entry(entry_id):
    """Delete one knowledge-base entry by its stable ID."""
    with STATE_LOCK:
        entries = load_knowledge_base()
        updated = [entry for entry in entries if entry["id"] != str(entry_id)]
        if len(updated) == len(entries):
            raise NotFoundError("Knowledge-base entry not found.")
        _save_knowledge_base(updated)


def get_unanswered_questions(user_id=None):
    """Return real unanswered messages plus starter examples for the training queue."""
    from db import get_db_connection

    state = _read_training_state()
    dismissed = {str(question).strip().casefold() for question in state["dismissed_questions"]}
    query = """
        SELECT message_text, COUNT(*) AS count
        FROM messages
        WHERE sender = 'user' AND is_unanswered = 1
    """
    parameters = ()
    if user_id:
        query += " AND user_id = ?"
        parameters = (user_id,)
    query += " GROUP BY message_text ORDER BY count DESC, message_text ASC"

    with get_db_connection() as connection:
        rows = connection.execute(query, parameters).fetchall()
    questions = [
        {"question": row["message_text"], "count": row["count"]}
        for row in rows
        if row["message_text"].strip().casefold() not in dismissed
    ]
    existing_questions = {item["question"].strip().casefold() for item in questions}
    for question in SAMPLE_UNANSWERED_QUESTIONS:
        normalized = question.casefold()
        if normalized not in dismissed and normalized not in existing_questions:
            questions.append({"question": question, "count": 0, "is_sample": True})
    return questions


def dismiss_unanswered_question(question_text):
    """Persist a question as dismissed so it stays hidden from the training queue."""
    question = str(question_text or "").strip()
    if not question:
        raise ValueError("Question text is required.")
    with STATE_LOCK:
        state = _read_training_state()
        dismissed = state["dismissed_questions"]
        if question.casefold() not in {str(item).strip().casefold() for item in dismissed}:
            dismissed.append(question)
        _save_training_state({"dismissed_questions": dismissed})


def list_intent_examples():
    """Return each intent tag and its example sentences."""
    intents = _read_json(INTENTS_PATH)
    if not isinstance(intents, list):
        raise ValueError("Intent data must be a JSON list.")
    result = {}
    for item in intents:
        if not isinstance(item, dict) or not item.get("intent") or not isinstance(item.get("patterns"), list):
            raise ValueError("Intent data contains an invalid entry.")
        result[str(item["intent"])] = item["patterns"]
    return result


def _update_intent_examples(intent_tag, update):
    """Read intent examples, apply one validated change, and write the file atomically."""
    with STATE_LOCK:
        intents = _read_json(INTENTS_PATH)
        if not isinstance(intents, list):
            raise ValueError("Intent data must be a JSON list.")
        target = next(
            (item for item in intents if isinstance(item, dict) and item.get("intent") == intent_tag),
            None,
        )
        if target is None:
            raise NotFoundError("Intent not found.")
        update(target, intents)
        _write_json_atomic(INTENTS_PATH, intents)


def add_intent_example(intent_tag, example_text):
    """Add a non-empty example sentence if it is not already used by any intent."""
    example = str(example_text or "").strip()
    if not example:
        raise ValueError("Example text is required.")

    def add(target, intents):
        normalized = clean_text(example)
        for item in intents:
            patterns = item.get("patterns", []) if isinstance(item, dict) else []
            if any(clean_text(str(pattern)) == normalized for pattern in patterns):
                raise ConflictError("This intent example already exists in an intent.")
        target.setdefault("patterns", []).append(example)

    _update_intent_examples(intent_tag, add)
    return {"intent": intent_tag, "example": example}


def remove_intent_example(intent_tag, example_text):
    """Remove an example sentence from the selected intent."""
    example = str(example_text or "").strip()

    def remove(target, intents):
        del intents
        patterns = target.get("patterns", [])
        updated = [pattern for pattern in patterns if str(pattern) != example]
        if len(updated) == len(patterns):
            raise NotFoundError("Intent example not found.")
        target["patterns"] = updated

    _update_intent_examples(intent_tag, remove)
    return {"intent": intent_tag, "removed": example}


def validate_intent_examples_for_retrain():
    """Require each configured intent to have at least eight non-empty examples."""
    intents = list_intent_examples()
    if not intents:
        raise ValueError("No intent examples were found.")
    for tag, patterns in intents.items():
        count = sum(1 for pattern in patterns if str(pattern).strip())
        if count < 8:
            raise ValueError(f"Intent '{tag}' must have at least 8 examples before retraining.")
    return True


def retrain_intent_model():
    """Retrain using the shared train.py function and record metrics after success."""
    validate_intent_examples_for_retrain()
    metrics = train_intent_model(INTENTS_PATH, MODEL_PATH)

    from nlp.intent import reload_intent_model
    reload_intent_model(MODEL_PATH)

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    last_training = {"timestamp": timestamp, **metrics}
    _save_training_state({"last_training": last_training})
    return {"status": "success", **last_training}


def get_last_training_status():
    """Return the timestamp and metrics of the last successful retraining."""
    return {"last_training": _read_training_state()["last_training"]}
