"""Unit tests for Train Assistant operations and unchanged public routes."""

import json
import os
import tempfile
import unittest
from unittest.mock import patch

import app as app_module
import db as database
import train_assistant as train_module
from nlp import pipeline as chat_pipeline
from nlp import intent as intent_module
from nlp import retrieval


def valid_entry(topic, questions=None):
    """Return a valid entry payload for knowledge-base operation tests."""
    return {
        "topic": topic,
        "question_variations": questions or [
            f"what is {topic.lower()}",
            f"explain {topic.lower()} concept",
            f"how does {topic.lower()} work",
        ],
        "answer": f"{topic} is a useful topic with a detailed explanation for this test.",
        "example": f"A simple example demonstrating {topic.lower()}.",
        "related_topic": "Core Concept",
    }


class TrainAssistantTests(unittest.TestCase):
    """Exercise the admin features against temporary data files."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.kb_path = os.path.join(self.temp_dir.name, "knowledge_base.json")
        self.intents_path = os.path.join(self.temp_dir.name, "intents.json")
        self.state_path = os.path.join(self.temp_dir.name, "training_state.json")
        self.model_path = os.path.join(self.temp_dir.name, "intent_model.joblib")
        self.original_paths = (
            train_module.KB_PATH,
            train_module.INTENTS_PATH,
            train_module.TRAINING_STATE_PATH,
            train_module.MODEL_PATH,
            app_module.ADMIN_PASSWORD,
            database.DB_PATH,
            retrieval.get_retriever(),
            intent_module._intent_pipeline,
            chat_pipeline.KB_ENTRIES,
            chat_pipeline.KB_BY_TOPIC,
        )

        base = {
            "topic": "Core Concept",
            "questions": [
                "what is foundational core concept",
                "explain the basic core idea",
                "how does the central concept work",
            ],
            "answer": "This is a base topic used for validating related-topic selection.",
            "example": "A general example for the core concept.",
            "related_topic": "Core Concept",
            "id": "core-concept",
        }
        with open(self.kb_path, "w", encoding="utf-8") as output:
            json.dump([base], output)
        with open(self.intents_path, "w", encoding="utf-8") as output:
            json.dump(
                [
                    {
                        "intent": tag,
                        "patterns": [f"{tag} sample phrase {index}" for index in range(8)],
                    }
                    for tag in (
                        "greeting",
                        "small_talk",
                        "domain_question",
                        "follow_up",
                        "memory_query",
                        "goodbye",
                    )
                ],
                output,
            )
        with open(self.state_path, "w", encoding="utf-8") as output:
            json.dump({"last_training": None, "dismissed_questions": []}, output)

        train_module.KB_PATH = self.kb_path
        train_module.INTENTS_PATH = self.intents_path
        train_module.TRAINING_STATE_PATH = self.state_path
        train_module.MODEL_PATH = self.model_path
        app_module.ADMIN_PASSWORD = "test-admin-password"
        database.DB_PATH = os.path.join(self.temp_dir.name, "chatbot.db")
        database.init_db()
        self.client = app_module.app.test_client()
        self.client.post(
            "/api/auth/register",
            json={"username": "test-user", "password": "test-password-123"},
        )
        self.user_id = self.client.get("/api/auth/me").get_json()["user_id"]

    def tearDown(self):
        (
            train_module.KB_PATH,
            train_module.INTENTS_PATH,
            train_module.TRAINING_STATE_PATH,
            train_module.MODEL_PATH,
            app_module.ADMIN_PASSWORD,
            database.DB_PATH,
            original_retriever,
            intent_module._intent_pipeline,
            chat_pipeline.KB_ENTRIES,
            chat_pipeline.KB_BY_TOPIC,
        ) = self.original_paths
        retrieval.set_retriever(original_retriever)
        self.temp_dir.cleanup()

    def admin_headers(self):
        """Return the valid admin header used by the API tests."""
        return {"X-Admin-Password": "test-admin-password"}

    def test_add_entry_writes_stable_id(self):
        entry = train_module.add_knowledge_entry(valid_entry("Regression"))
        self.assertTrue(entry["id"])
        reloaded = train_module.load_knowledge_base()
        self.assertEqual(reloaded[-1]["id"], entry["id"])

    def test_edit_entry_preserves_id(self):
        entry = train_module.add_knowledge_entry(valid_entry("Regression"))
        update = valid_entry("Regression")
        update["answer"] += " Extra detail."
        updated = train_module.edit_knowledge_entry(entry["id"], update)
        self.assertEqual(updated["id"], entry["id"])
        self.assertIn("Extra detail", updated["answer"])

    def test_delete_entry_removes_it(self):
        entry = train_module.add_knowledge_entry(valid_entry("Regression"))
        train_module.delete_knowledge_entry(entry["id"])
        self.assertNotIn(entry["id"], [item["id"] for item in train_module.load_knowledge_base()])

    def test_duplicate_topic_is_case_insensitive_conflict(self):
        train_module.add_knowledge_entry(valid_entry("Regression"))
        with self.assertRaises(train_module.ConflictError):
            train_module.add_knowledge_entry(valid_entry("regression"))

    def test_too_few_question_variations_are_rejected(self):
        payload = valid_entry("Regression")
        payload["question_variations"] = ["what is regression", "explain regression"]
        with self.assertRaisesRegex(ValueError, "At least 3"):
            train_module.add_knowledge_entry(payload)

    def test_empty_question_variation_is_rejected(self):
        payload = valid_entry("Regression")
        payload["question_variations"] = ["first question", "", "third question"]
        with self.assertRaisesRegex(ValueError, "empty lines"):
            train_module.add_knowledge_entry(payload)

    def test_question_similarity_conflict_reports_topic(self):
        train_module.add_knowledge_entry(
            valid_entry(
                "Tokenization",
                [
                    "what is tokenization in nlp",
                    "explain tokenization in natural language",
                    "how does tokenization work in text",
                ],
            )
        )
        with self.assertRaisesRegex(train_module.ConflictError, "Tokenization"):
            train_module.add_knowledge_entry(
                valid_entry(
                    "Text Splitting",
                    [
                        "what is tokenization in nlp",
                        "explain tokenization in natural language",
                        "how does tokenization work in text",
                    ],
                )
            )

    def test_new_entry_is_available_in_retrieval_index_immediately(self):
        train_module.add_knowledge_entry(valid_entry("Regression"))
        result = retrieval.get_retriever().retrieve("what is regression")
        self.assertEqual(result["topic"], "Regression")
        self.assertTrue(result["is_above_threshold"])

    def test_intent_example_duplicate_is_rejected_across_data(self):
        train_module.add_intent_example("greeting", "hello again there")
        with self.assertRaises(train_module.ConflictError):
            train_module.add_intent_example("goodbye", "hello again there")

    def test_intent_example_can_be_removed(self):
        train_module.add_intent_example("greeting", "good to see you")
        result = train_module.remove_intent_example("greeting", "good to see you")
        self.assertEqual(result["removed"], "good to see you")

    def test_retraining_requires_eight_examples_per_intent(self):
        with open(self.intents_path, "r", encoding="utf-8") as source:
            intents = json.load(source)
        intents[0]["patterns"] = intents[0]["patterns"][:7]
        with open(self.intents_path, "w", encoding="utf-8") as output:
            json.dump(intents, output)
        with self.assertRaisesRegex(ValueError, "at least 8"):
            train_module.retrain_intent_model()

    def test_successful_retraining_returns_and_persists_metrics(self):
        metrics = train_module.retrain_intent_model()
        self.assertEqual(metrics["status"], "success")
        for name in ("accuracy", "precision", "recall", "f1_score"):
            self.assertGreaterEqual(metrics[name], 0)
            self.assertLessEqual(metrics[name], 1)
        self.assertEqual(len(metrics["labels"]), len(metrics["confusion_matrix"]))
        self.assertTrue(
            all(len(row) == len(metrics["labels"]) for row in metrics["confusion_matrix"])
        )
        self.assertEqual(
            sum(sum(row) for row in metrics["confusion_matrix"]),
            metrics["evaluation_examples"],
        )
        with open(self.state_path, "r", encoding="utf-8") as source:
            saved_state = json.load(source)
        self.assertEqual(saved_state["last_training"]["accuracy"], metrics["accuracy"])
        self.assertEqual(
            saved_state["last_training"]["confusion_matrix"],
            metrics["confusion_matrix"],
        )

    def test_unanswered_questions_are_counted_and_dismissible(self):
        for index in range(2):
            database.save_message(
                user_id="student",
                conversation_id=f"unanswered-{index}",
                sender="user",
                text="What is a new topic?",
                is_unanswered=True,
            )
        questions = train_module.get_unanswered_questions("student")
        matching = next(item for item in questions if item["question"] == "What is a new topic?")
        self.assertEqual(matching["count"], 2)
        train_module.dismiss_unanswered_question("What is a new topic?")
        self.assertNotIn(
            "What is a new topic?",
            [item["question"] for item in train_module.get_unanswered_questions("student")],
        )

    def test_sample_unanswered_questions_are_available_and_dismissible(self):
        questions = train_module.get_unanswered_questions("student")
        sample = next(
            item for item in questions
            if item["question"] == "Why does the moon change shape?"
        )
        self.assertTrue(sample["is_sample"])
        self.assertEqual(sample["count"], 0)

        train_module.dismiss_unanswered_question(sample["question"])
        remaining = train_module.get_unanswered_questions("student")
        self.assertNotIn(
            sample["question"],
            [item["question"] for item in remaining],
        )

    def test_low_confidence_question_can_be_answered_from_train_assistant_queue(self):
        question = "How do solar sails work?"
        retriever = type(
            "LowConfidenceRetriever",
            (),
            {
                "get_query_terms_and_weights": lambda self, text: [],
                "retrieve": lambda self, text, threshold: {
                    "similarity": 0.12,
                    "matched_question": "What is NLP?",
                    "topic": "Core Concept",
                    "is_above_threshold": False,
                    "entry": None,
                    "runner_up_topics": ["Core Concept"],
                },
            },
        )()
        with patch.object(chat_pipeline, "predict_intent", return_value={
            "intent": "domain_question",
            "confidence": 0.8,
            "top_3": [{"intent": "domain_question", "confidence": 0.8}],
        }), patch.object(chat_pipeline, "get_retriever", return_value=retriever):
            result = chat_pipeline.process_message(
                user_id=self.user_id,
                text=question,
                conversation_id="unanswered-solar-sail",
            )

        self.assertTrue(result["is_unanswered"])
        self.assertIn("outside what I can currently answer", result["reply"])
        self.assertIn("unanswered questions list", result["reply"])
        queue_response = self.client.get(
            "/api/unanswered",
            headers=self.admin_headers(),
        )
        self.assertEqual(queue_response.status_code, 200)
        self.assertIn(
            question,
            [item["question"] for item in queue_response.get_json()["items"]],
        )

        entry_payload = valid_entry(
            "Solar Sails",
            [
                question,
                "What are solar sails?",
                "How can spacecraft move using sunlight?",
            ],
        )
        saved_entry = self.client.post(
            "/api/kb",
            headers=self.admin_headers(),
            json=entry_payload,
        )
        self.assertEqual(saved_entry.status_code, 201)
        dismissed = self.client.post(
            "/api/unanswered/dismiss",
            headers=self.admin_headers(),
            json={"question": question},
        )
        self.assertEqual(dismissed.status_code, 200)
        remaining = self.client.get(
            "/api/unanswered",
            headers=self.admin_headers(),
        ).get_json()["items"]
        self.assertNotIn(question, [item["question"] for item in remaining])

    def test_stats_api_returns_user_scoped_analytics_without_double_counting_queries(self):
        for sender in ("user", "bot"):
            database.save_message(
                user_id=self.user_id,
                conversation_id="answered-chat",
                sender=sender,
                text="What is NLP?" if sender == "user" else "NLP is natural language processing.",
                intent="domain_question",
                topic="NLP",
                confidence=0.8,
                similarity=0.9,
            )
            database.save_message(
                user_id=self.user_id,
                conversation_id="unanswered-chat",
                sender=sender,
                text="What is a new topic?" if sender == "user" else "I am not sure.",
                intent="domain_question",
                confidence=0.4,
                similarity=0.1,
                is_unanswered=True,
            )

        database.save_message(
            user_id="another-user",
            conversation_id="other-chat",
            sender="user",
            text="Other user's question",
            topic="Other",
        )

        response = self.client.get("/api/stats?user_id=another-user")
        self.assertEqual(response.status_code, 200)
        stats = response.get_json()

        self.assertEqual(stats["total_chats"], 2)
        self.assertEqual(stats["total_messages"], 4)
        self.assertEqual(stats["total_user_messages"], 2)
        self.assertEqual(stats["unanswered_questions"], 1)
        self.assertEqual(stats["unanswered_rate"], 0.5)
        self.assertEqual(stats["most_asked_topic"], "NLP")
        self.assertEqual(stats["topics"], [{"topic": "NLP", "count": 1}])
        self.assertEqual(stats["intents"], [{"intent": "domain_question", "count": 2}])
        self.assertEqual(
            stats["unanswered"],
            [{"question": "What is a new topic?", "count": 1}],
        )
        self.assertEqual(len(stats["daily_activity"]), 14)
        self.assertEqual(stats["daily_activity"][-1]["user_messages"], 2)
        self.assertEqual(stats["daily_activity"][-1]["unanswered"], 1)

    def test_train_endpoints_require_admin_password(self):
        response = self.client.get("/api/kb")
        self.assertEqual(response.status_code, 401)

    def test_authenticated_knowledge_base_endpoint_returns_entries(self):
        response = self.client.get("/api/kb", headers=self.admin_headers())
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.get_json()["entries"]), 1)

    def test_authenticated_chat_page_and_quick_questions_are_available(self):
        page = self.client.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertIn(b'id="analytics-tab"', page.data)
        self.assertIn(b'id="btn-refresh-analytics"', page.data)
        self.assertIn(b'id="kb-list-tab-button"', page.data)
        self.assertIn(b'id="kb-form-tab-button"', page.data)
        self.assertEqual(self.client.get("/api/quick_questions").status_code, 200)

    def test_intent_example_api_adds_sentence(self):
        response = self.client.post(
            "/api/intents/greeting/examples",
            headers=self.admin_headers(),
            json={"example": "hello from the test"},
        )
        self.assertEqual(response.status_code, 201)


if __name__ == "__main__":
    unittest.main()
