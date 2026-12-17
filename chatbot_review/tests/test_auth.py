"""Tests for account authentication and account-scoped chat access."""

import os
import tempfile
import unittest

import app as app_module
import db as database


class AuthenticationTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.original_db_path = database.DB_PATH
        database.DB_PATH = os.path.join(self.temp_dir.name, "chatbot.db")
        database.init_db()
        self.client = app_module.app.test_client()

    def tearDown(self):
        database.DB_PATH = self.original_db_path
        self.temp_dir.cleanup()

    def register(self, client, username):
        return client.post(
            "/api/auth/register",
            json={"username": username, "password": "correct-horse-battery"},
        )

    def test_login_page_and_application_api_require_authentication(self):
        self.assertEqual(self.client.get("/").status_code, 302)
        self.assertEqual(self.client.get("/login").status_code, 200)
        self.assertEqual(self.client.get("/api/history").status_code, 401)

    def test_registration_hashes_password_and_duplicate_usernames_are_rejected(self):
        response = self.register(self.client, "Learner")
        self.assertEqual(response.status_code, 201)
        account = database.get_account_by_username("learner")
        self.assertIsNotNone(account)
        self.assertNotEqual(account["password_hash"], "correct-horse-battery")
        self.assertEqual(self.register(self.client, "learner").status_code, 409)

    def test_login_rejects_invalid_credentials(self):
        self.register(self.client, "Learner")
        login_client = app_module.app.test_client()
        response = login_client.post(
            "/api/auth/login",
            json={"username": "Learner", "password": "wrong-password"},
        )
        self.assertEqual(response.status_code, 401)
        self.assertEqual(login_client.get("/api/auth/me").get_json()["authenticated"], False)

    def test_login_accepts_registered_credentials_case_insensitively(self):
        self.register(self.client, "Learner")
        login_client = app_module.app.test_client()
        response = login_client.post(
            "/api/auth/login",
            json={"username": "LEARNER", "password": "correct-horse-battery"},
        )
        self.assertEqual(response.status_code, 200)
        self.assertTrue(login_client.get("/api/auth/me").get_json()["authenticated"])

    def test_users_cannot_view_or_delete_another_users_conversation(self):
        self.register(self.client, "first-user")
        other_client = app_module.app.test_client()
        self.register(other_client, "second-user")
        other_user_id = other_client.get("/api/auth/me").get_json()["user_id"]
        database.save_message(
            user_id=other_user_id,
            conversation_id="private-conversation",
            sender="user",
            text="private message",
        )

        transcript = self.client.get("/api/history/private-conversation")
        deletion = self.client.delete("/api/history/private-conversation")
        self.assertEqual(transcript.status_code, 404)
        self.assertEqual(deletion.status_code, 404)
        self.assertEqual(
            database.get_conversation_messages("private-conversation", other_user_id)[0]["message_text"],
            "private message",
        )
        with self.assertRaises(database.ConversationOwnershipError):
            database.save_message(
                user_id=self.client.get("/api/auth/me").get_json()["user_id"],
                conversation_id="private-conversation",
                sender="user",
                text="attempted message",
            )


if __name__ == "__main__":
    unittest.main()
