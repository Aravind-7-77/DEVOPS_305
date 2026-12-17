"""
NLP Pipeline Coordinator (nlp/pipeline.py)
------------------------------------------
Coordinates the complete end-to-end conversation and text processing flow:
1. Input validation & trimming
2. Text Preprocessing (NLTK cleaning, tokenizing, stop-word removal, lemmatization)
3. Intent Classification (TF-IDF + Logistic Regression)
4. Context & Memory Management (User name extraction, previous questions, last topic)
5. Information Retrieval (TF-IDF + Cosine Similarity over knowledge base)
6. Response Generation (including follow-ups, low-similarity fallbacks, and related topic suggestions)
7. SQLite Database Persistence (unless running in dry-run mode for the Text Processing tab)

Both the Chat tab and the Text Processing workflow view call process_message().
"""

import json
import os
import random

from db import (
    get_last_user_questions,
    get_user_profile,
    save_message,
    set_user_last_topic,
    set_user_name,
)
from .intent import extract_user_name, predict_intent
from .preprocess import preprocess
from .retrieval import get_retriever

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SMALL_TALK_PATH = os.path.join(BASE_DIR, "data", "small_talk.json")
KB_PATH = os.path.join(BASE_DIR, "data", "knowledge_base.json")

# Load small talk dataset
with open(SMALL_TALK_PATH, "r", encoding="utf-8") as f:
    SMALL_TALK_DATA = json.load(f)


def reload_knowledge_base():
    """Reload the curated knowledge base from disk for hot updates without restarting the app."""
    global KB_ENTRIES, KB_BY_TOPIC
    try:
        with open(KB_PATH, "r", encoding="utf-8") as f:
            KB_ENTRIES = json.load(f)
    except Exception:
        KB_ENTRIES = []
    KB_BY_TOPIC = {str(entry["topic"]).lower(): entry for entry in KB_ENTRIES if isinstance(entry, dict) and "topic" in entry}


reload_knowledge_base()


def _match_small_talk_subtype(text: str) -> str:
    """
    Identifies specific subcategory under small_talk
    (how_are_you, who_are_you, thanks, greeting, goodbye).
    """
    text_lower = text.lower()
    for category, content in SMALL_TALK_DATA.items():
        for pattern in content.get("patterns", []):
            if pattern in text_lower:
                return category
    return "who_are_you"


def process_message(
    user_id: str,
    text: str,
    conversation_id: str | None = None,
    is_dry_run: bool = False,
) -> dict:
    """
    Main entry point for processing any message through the NLP pipeline.
    Arguments:
      user_id: Unique identifier for the user session
      text: The user's input string
      conversation_id: Optional ID of the chat conversation
      is_dry_run: When True, bypasses saving to the SQLite database
                  (used by the Text Processing workflow tab).

    Returns:
      A dictionary containing the generated response, intent metadata,
      and every intermediate step of the NLP pipeline.
    """
    # 1. Validation & Input Length Safeguard (handles empty and very long input)
    raw_input = (text or "").strip()
    if not raw_input:
        empty_reply = "Please type a message or question so I can assist you!"
        return {
            "reply": empty_reply,
            "intent": "empty_input",
            "confidence": 1.0,
            "top_intents": [{"intent": "empty_input", "confidence": 1.0}],
            "topic": None,
            "similarity": 0.0,
            "matched_question": None,
            "related_topic": None,
            "is_unanswered": False,
            "pipeline_steps": {
                "original": "",
                "cleaned": "",
                "tokens": [],
                "no_stopwords": [],
                "lemmas": [],
                "tfidf_terms": [],
                "intent_prediction": {"intent": "empty_input", "confidence": 1.0, "top_3": []},
                "retrieval": {
                    "matched_question": "None",
                    "similarity": 0.0,
                    "topic": "None",
                    "status": "empty",
                },
                "final_response": empty_reply,
                "saved_to_history": False,
            },
        }

    # Truncate extremely long inputs (> 1000 characters) to avoid buffer anomalies
    sanitized_text = raw_input[:1000]

    # 2. Text Preprocessing (NLTK)
    prep_result = preprocess(sanitized_text)
    cleaned = prep_result["cleaned"]
    tokens = prep_result["tokens"]
    no_stopwords = prep_result["no_stopwords"]
    lemmas = prep_result["lemmas"]

    # 3. Intent Classification (TF-IDF + Logistic Regression)
    intent_data = predict_intent(sanitized_text)
    predicted_intent = intent_data["intent"]
    confidence = intent_data["confidence"]
    top_intents = intent_data["top_3"]

    # Check for name declaration override (e.g. "My name is John")
    detected_name = extract_user_name(sanitized_text)
    if detected_name and not is_dry_run:
        set_user_name(user_id, detected_name)

    # 4. Context & Profile Fetch
    profile = get_user_profile(user_id)
    user_name = detected_name if detected_name else profile.get("name")
    last_topic = profile.get("last_topic")

    # 5. TF-IDF Term Extraction for Workflow Visualization
    retrieval_error = None
    try:
        retriever = get_retriever()
        tfidf_terms = retriever.get_query_terms_and_weights(sanitized_text)
    except (OSError, ValueError, KeyError, TypeError) as error:
        retriever = None
        tfidf_terms = []
        retrieval_error = str(error)

    # Variables for response generation
    reply = ""
    topic = None
    similarity_score = 0.0
    matched_question = None
    related_topic = None
    is_unanswered = False
    retrieval_status = "skipped"

    # 6. Intent Routing & Business Logic
    lower_text = sanitized_text.lower()

    # Special check: If user asks what their name is
    is_name_query = any(phrase in lower_text for phrase in ["my name", "what is my name", "do you remember my name", "who am i"])

    if detected_name:
        reply = f"Nice to meet you, {detected_name}! I have remembered your name. What would you like to learn about NLP, AI, or Machine Learning today?"
        predicted_intent = "small_talk"

    elif is_name_query:
        predicted_intent = "memory_query"
        if user_name:
            reply = f"You told me your name is {user_name}! It's great to be chatting with you."
        else:
            reply = "You haven't told me your name yet! You can tell me by saying 'My name is [your name]'."

    elif predicted_intent == "greeting":
        greeting_responses = SMALL_TALK_DATA["greeting"]["responses"]
        base_greeting = random.choice(greeting_responses)
        if user_name:
            reply = f"Hello {user_name}! {base_greeting}"
        else:
            reply = base_greeting

    elif predicted_intent == "goodbye":
        bye_responses = SMALL_TALK_DATA["goodbye"]["responses"]
        reply = random.choice(bye_responses)

    elif predicted_intent == "small_talk":
        subtype = _match_small_talk_subtype(sanitized_text)
        cat_data = SMALL_TALK_DATA.get(subtype, SMALL_TALK_DATA["who_are_you"])
        reply = random.choice(cat_data["responses"])

    elif predicted_intent == "memory_query":
        # User asking about past questions ("what did I ask before?")
        past_questions = get_last_user_questions(user_id, limit=3)
        # Filter out current message if it matches
        filtered_questions = [
            q["message_text"]
            for q in past_questions
            if q["message_text"].strip().lower() != sanitized_text.lower()
        ]

        if filtered_questions:
            formatted_list = "\n".join([f"{i+1}. \"{q}\"" for i, q in enumerate(filtered_questions[:3])])
            reply = f"Here are the recent questions you asked me:\n{formatted_list}"
        else:
            reply = "You haven't asked any prior domain questions in this session yet! Feel free to ask about any AI or NLP concept."

    elif predicted_intent == "follow_up":
        # Follow-up on the last discussed topic
        if last_topic and last_topic.lower() in KB_BY_TOPIC:
            kb_entry = KB_BY_TOPIC[last_topic.lower()]
            topic = kb_entry["topic"]
            related_topic = kb_entry["related_topic"]
            reply = (
                f"Continuing on **{topic}**:\n\n"
                f"💡 **Practical Example:** {kb_entry['example']}\n\n"
                f"📌 **Key Summary:** {kb_entry['answer']}\n\n"
                f"🔗 Next, would you like to explore **{related_topic}**?"
            )
            similarity_score = 1.0
            matched_question = f"Follow-up on {topic}"
            retrieval_status = "contextual_follow_up"
        else:
            reply = (
                "We haven't discussed a specific AI or NLP topic yet in our conversation. "
                "Ask me something like 'What is NLP?' or 'Explain Overfitting' first, and then ask follow-ups!"
            )

    else:
        # Default: domain_question -> Knowledge Base TF-IDF + Cosine Similarity
        if retriever is None:
            reply = f"The knowledge base is currently unavailable: {retrieval_error}"
            retrieval_status = "unavailable"
        else:
            ret_result = retriever.retrieve(sanitized_text, threshold=0.30)
            similarity_score = ret_result["similarity"]
            matched_question = ret_result["matched_question"]
            topic = ret_result["topic"]

            if ret_result["is_above_threshold"] and ret_result["entry"]:
                entry = ret_result["entry"]
                related_topic = entry.get("related_topic")
                reply = (
                    f"{entry['answer']}\n\n"
                    f"💡 **Example:** {entry['example']}\n\n"
                    f"🔗 **Related topic:** You might also find **{related_topic}** interesting."
                )
                retrieval_status = "matched"
                # Update user's last discussed topic in memory
                if not is_dry_run:
                    set_user_last_topic(user_id, entry["topic"])
            else:
                # Low similarity means the knowledge base does not have a reliable answer.
                is_unanswered = True
                retrieval_status = "low_confidence"
                runners = ret_result.get("runner_up_topics", [])
                runner_str = " or ".join([f"**{r}**" for r in runners]) if runners else None
                suggestions = (
                    f" The closest topics I found were {runner_str}."
                    if runner_str
                    else ""
                )
                reply = (
                    "I don't have a reliable answer for that in my knowledge base yet, "
                    "so this appears to be outside what I can currently answer. "
                    "I've added your question to the unanswered questions list for review."
                    f"{suggestions} Please try rephrasing it or ask about AI, Machine Learning, or NLP."
                )

    # 7. Database Persistence (SQLite)
    conv_id = conversation_id or f"conv_{user_id}"
    if not is_dry_run:
        # Save user message
        save_message(
            user_id=user_id,
            conversation_id=conv_id,
            sender="user",
            text=sanitized_text,
            intent=predicted_intent,
            topic=topic,
            confidence=confidence,
            similarity=similarity_score,
            is_unanswered=is_unanswered,
        )
        # Save bot response
        save_message(
            user_id=user_id,
            conversation_id=conv_id,
            sender="bot",
            text=reply,
            intent=predicted_intent,
            topic=topic,
            confidence=confidence,
            similarity=similarity_score,
            is_unanswered=is_unanswered,
        )

    # 8. Detailed Pipeline Artifacts for Workflow View
    pipeline_steps = {
        "original": sanitized_text,
        "cleaned": cleaned,
        "tokens": tokens,
        "no_stopwords": no_stopwords,
        "lemmas": lemmas,
        "tfidf_terms": tfidf_terms,
        "intent_prediction": {
            "intent": predicted_intent,
            "confidence": confidence,
            "top_3": top_intents,
        },
        "retrieval": {
            "matched_question": matched_question or "N/A",
            "similarity": similarity_score,
            "topic": topic or "N/A",
            "status": retrieval_status,
        },
        "final_response": reply,
        "saved_to_history": not is_dry_run,
    }

    return {
        "reply": reply,
        "intent": predicted_intent,
        "confidence": confidence,
        "top_intents": top_intents,
        "topic": topic,
        "similarity": similarity_score,
        "matched_question": matched_question,
        "related_topic": related_topic,
        "is_unanswered": is_unanswered,
        "conversation_id": conv_id,
        "pipeline_steps": pipeline_steps,
    }
