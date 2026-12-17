"""
Flask Web Application (app.py)
------------------------------
This file runs the Flask web server and exposes both web page rendering and JSON APIs
for the frontend tabs:
1. / : Main single-page NLP Knowledge Assistant web app with its application tabs
2. /api/chat : Processes real-time chat messages and updates SQLite database
3. /api/process_text : Workflow analyzer endpoint (dry run, does not persist to database)
4. /api/history : Retrieves past chat conversations grouped by date with search support
5. /api/history/<id> : Fetches individual conversation transcripts or deletes a chat
6. /api/stats : Per-user conversation, message, topic, intent, and unanswered-query analytics
7. /api/quick_questions : Suggested questions for quick clicks

Offline Operation:
All dependencies run locally. No third-party API keys or internet connections required.
"""

import os
import re
import secrets
import uuid
from flask import Flask, jsonify, redirect, render_template, request, session
from werkzeug.security import check_password_hash, generate_password_hash

import db
from nlp.pipeline import process_message
from train_assistant import (
    add_knowledge_entry,
    add_intent_example,
    delete_knowledge_entry,
    dismiss_unanswered_question,
    edit_knowledge_entry,
    get_last_training_status,
    get_unanswered_questions,
    list_intent_examples,
    load_knowledge_base,
    remove_intent_example,
    retrain_intent_model,
    ConflictError,
    NotFoundError,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "admin123")


def require_admin():
    """Allow access only when the admin password is supplied in the request header."""
    supplied = request.headers.get("X-Admin-Password") or request.headers.get("Admin-Password")
    if supplied != ADMIN_PASSWORD:
        return False
    return True


app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates"),
    static_folder=os.path.join(BASE_DIR, "static"),
)
app.config.update(
    SECRET_KEY=os.environ.get("APP_SECRET_KEY") or secrets.token_hex(32),
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
)


@app.before_request
def require_login_for_application():
    if request.path.startswith("/api/") and request.path not in {
        "/api/auth/me",
        "/api/auth/login",
        "/api/auth/register",
    } and "user_id" not in session:
        return jsonify({"error": "Please sign in to continue."}), 401


@app.route("/login")
def login_page():
    if "user_id" in session:
        return redirect("/")
    return render_template("login.html")


@app.route("/")
def index():
    """
    Renders the unified single-page application and its six tab screens.
    """
    if "user_id" not in session:
        return redirect("/login")
    return render_template("index.html", username=session["username"])


@app.route("/api/auth/me", methods=["GET"])
def api_auth_me():
    if "user_id" not in session:
        return jsonify({"authenticated": False})
    return jsonify(
        {
            "authenticated": True,
            "username": session["username"],
            "user_id": session["user_id"],
        }
    )


@app.route("/api/auth/register", methods=["POST"])
def api_register():
    data = request.get_json(silent=True) or {}
    username = data.get("username", "")
    password = data.get("password", "")
    if not isinstance(username, str) or not isinstance(password, str):
        return jsonify({"error": "Enter a valid username and password."}), 400
    username = username.strip()
    if not re.fullmatch(r"[A-Za-z0-9_.-]{3,32}", username):
        return jsonify(
            {"error": "Username must be 3–32 characters: letters, numbers, dots, dashes, or underscores."}
        ), 400
    if len(password) < 8 or len(password) > 128:
        return jsonify({"error": "Password must be between 8 and 128 characters."}), 400
    user_id = uuid.uuid4().hex
    if not db.create_account(user_id, username, generate_password_hash(password)):
        return jsonify({"error": "That username is already registered."}), 409
    session.clear()
    session["user_id"] = user_id
    session["username"] = username
    return jsonify({"authenticated": True, "username": username}), 201


@app.route("/api/auth/login", methods=["POST"])
def api_login():
    data = request.get_json(silent=True) or {}
    username = data.get("username", "")
    password = data.get("password", "")
    if not isinstance(username, str) or not isinstance(password, str):
        return jsonify({"error": "Invalid username or password."}), 401
    account = db.get_account_by_username(username.strip())
    if not account or not check_password_hash(account["password_hash"], password):
        return jsonify({"error": "Invalid username or password."}), 401
    session.clear()
    session["user_id"] = account["user_id"]
    session["username"] = account["username"]
    return jsonify({"authenticated": True, "username": account["username"]})


@app.route("/api/auth/logout", methods=["POST"])
def api_logout():
    session.clear()
    return jsonify({"authenticated": False})


@app.route("/api/chat", methods=["POST"])
def api_chat():
    """
    Handles user chat messages.
    Invokes the complete NLP pipeline and records conversation into SQLite.
    """
    data = request.get_json(silent=True) or {}
    user_id = session["user_id"]
    message_text = data.get("message", "").strip()
    conversation_id = data.get("conversation_id")

    # Fallback default conversation ID
    if not conversation_id:
        conversation_id = f"conv_{user_id}"

    try:
        result = process_message(
            user_id=user_id,
            text=message_text,
            conversation_id=conversation_id,
            is_dry_run=False,
        )
        return jsonify(result)
    except db.ConversationOwnershipError:
        return jsonify({"error": "Conversation not found."}), 404
    except (OSError, ValueError, KeyError, TypeError) as exc:
        app.logger.error("Chat processing failed because project data could not be loaded: %s", exc)
        return jsonify(
            {
                "reply": "I could not process that message because required chatbot data is unavailable or invalid.",
                "intent": "error",
                "confidence": 0.0,
                "error": "Chatbot data or model unavailable.",
            }
        ), 503


@app.route("/api/process_text", methods=["POST"])
def api_process_text():
    """
    Workflow inspection endpoint for the 'Text Processing' tab.
    Allows user to test any custom sentence and inspect every intermediate step
    without recording the sentence to chat history (dry run mode).
    """
    data = request.get_json(silent=True) or {}
    text = data.get("text", "").strip()

    try:
        result = process_message(
            user_id="workflow_tester",
            text=text,
            conversation_id="temp_workflow_session",
            is_dry_run=True,
        )
        return jsonify(result)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        app.logger.error("Text processing failed because project data could not be loaded: %s", exc)
        return jsonify({"error": "Chatbot data or model unavailable."}), 503


@app.route("/api/history", methods=["GET"])
def api_get_history():
    """
    Retrieves all past conversations for a user grouped by date.
    Supports optional search filter: /api/history?user_id=X&search=keyword
    """
    user_id = session["user_id"]
    search_query = request.args.get("search", "").strip()

    history = db.get_history(user_id=user_id, search_query=search_query if search_query else None)
    return jsonify({"history": history})


@app.route("/api/history/<conversation_id>", methods=["GET"])
def api_get_conversation_messages(conversation_id):
    """
    Retrieves all messages for a specific conversation ID in chronological order.
    """
    user_id = session["user_id"]
    messages = db.get_conversation_messages(conversation_id, user_id)
    if not messages:
        return jsonify({"error": "Conversation not found."}), 404
    return jsonify({"conversation_id": conversation_id, "messages": messages})


@app.route("/api/history/<conversation_id>", methods=["DELETE"])
def api_delete_conversation(conversation_id):
    """
    Deletes a single conversation and its messages.
    """
    if not db.delete_conversation(conversation_id, session["user_id"]):
        return jsonify({"error": "Conversation not found."}), 404
    return jsonify({"status": "success", "message": f"Conversation {conversation_id} deleted."})


@app.route("/api/history", methods=["DELETE"])
def api_clear_all_history():
    """
    Clears all conversations and messages for the user.
    """
    user_id = session["user_id"]
    db.clear_all_history(user_id)
    return jsonify({"status": "success", "message": "All chat history cleared."})


@app.route("/api/stats", methods=["GET"])
def api_get_stats():
    """
    Returns summary metrics:
    - total conversations
    - total messages
    - most frequently queried domain topic
    """
    user_id = session["user_id"]
    stats = db.get_stats(user_id)
    return jsonify(stats)


@app.route("/api/quick_questions", methods=["GET"])
def api_get_quick_questions():
    """
    Returns suggested quick questions for the chips in the chat UI.
    """
    quick_qs = [
        "What is NLP?",
        "Difference between AI and ML",
        "Hello",
        "What did I ask before?",
    ]
    return jsonify({"quick_questions": quick_qs})


@app.route("/api/kb", methods=["GET"])
def api_list_kb():
    """Return all knowledge-base entries with their ids in JSON form."""
    if not require_admin():
        return jsonify({"error": "Admin password required."}), 401
    try:
        return jsonify({"entries": load_knowledge_base()})
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/kb", methods=["POST"])
def api_add_kb_entry():
    """Create a new knowledge-base entry after validating the form."""
    if not require_admin():
        return jsonify({"error": "Admin password required."}), 401
    data = request.get_json(silent=True) or {}
    try:
        entry = add_knowledge_entry(data)
        return jsonify({"status": "success", "entry": entry}), 201
    except ConflictError as exc:
        return jsonify({"error": str(exc)}), 409
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/kb/<entry_id>", methods=["PUT"])
def api_edit_kb_entry(entry_id):
    """Edit an existing knowledge-base entry by id."""
    if not require_admin():
        return jsonify({"error": "Admin password required."}), 401
    data = request.get_json(silent=True) or {}
    try:
        entry = edit_knowledge_entry(entry_id, data)
        return jsonify({"status": "success", "entry": entry})
    except NotFoundError as exc:
        return jsonify({"error": str(exc)}), 404
    except ConflictError as exc:
        return jsonify({"error": str(exc)}), 409
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/kb/<entry_id>", methods=["DELETE"])
def api_delete_kb_entry(entry_id):
    """Delete a knowledge-base entry by id with confirmation from the client."""
    if not require_admin():
        return jsonify({"error": "Admin password required."}), 401
    try:
        delete_knowledge_entry(entry_id)
        return jsonify({"status": "success"})
    except NotFoundError as exc:
        return jsonify({"error": str(exc)}), 404
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/unanswered", methods=["GET"])
def api_get_unanswered():
    """Return unanswered questions grouped by question text with counts."""
    if not require_admin():
        return jsonify({"error": "Admin password required."}), 401
    user_id = request.args.get("user_id")
    try:
        return jsonify({"items": get_unanswered_questions(user_id)})
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/unanswered/dismiss", methods=["POST"])
def api_dismiss_unanswered():
    """Hide a question from the unanswered list for future requests."""
    if not require_admin():
        return jsonify({"error": "Admin password required."}), 401
    data = request.get_json(silent=True) or {}
    question = data.get("question")
    try:
        dismiss_unanswered_question(question)
        return jsonify({"status": "success"})
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/intents", methods=["GET"])
def api_get_intents():
    """Return all intents and their stored example sentences."""
    if not require_admin():
        return jsonify({"error": "Admin password required."}), 401
    try:
        return jsonify({"intents": list_intent_examples()})
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/intents/<intent_tag>/examples", methods=["POST"])
def api_add_intent_example(intent_tag):
    """Add one example sentence to a specific intent tag."""
    if not require_admin():
        return jsonify({"error": "Admin password required."}), 401
    data = request.get_json(silent=True) or {}
    try:
        result = add_intent_example(intent_tag, data.get("example", ""))
        return jsonify({"status": "success", "example": result}), 201
    except NotFoundError as exc:
        return jsonify({"error": str(exc)}), 404
    except ConflictError as exc:
        return jsonify({"error": str(exc)}), 409
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/intents/<intent_tag>/examples", methods=["DELETE"])
def api_delete_intent_example(intent_tag):
    """Remove one example sentence from a specific intent tag."""
    if not require_admin():
        return jsonify({"error": "Admin password required."}), 401
    data = request.get_json(silent=True) or {}
    try:
        result = remove_intent_example(intent_tag, data.get("example", ""))
        return jsonify({"status": "success", "example": result})
    except NotFoundError as exc:
        return jsonify({"error": str(exc)}), 404
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@app.route("/api/retrain", methods=["POST"])
def api_retrain_model():
    """Retrain the intent model and return the metrics from the validation split."""
    if not require_admin():
        return jsonify({"error": "Admin password required."}), 401
    try:
        metrics = retrain_intent_model()
        return jsonify(metrics)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Retraining failed: {exc}"}), 500


@app.route("/api/train_status", methods=["GET"])
def api_train_status():
    """Return the timestamp and performance of the last successful training run."""
    if not require_admin():
        return jsonify({"error": "Admin password required."}), 401
    try:
        return jsonify(get_last_training_status())
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    # Ensure database is initialized
    db.init_db()
    print("=" * 60)
    print("  NLP Knowledge Assistant - Server Starting")
    print("  Open your browser at: http://127.0.0.1:5000")
    print("=" * 60)
    app.run(host="127.0.0.1", port=5000, debug=True, use_reloader=False)
