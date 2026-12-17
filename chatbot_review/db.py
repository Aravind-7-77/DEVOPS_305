"""
Database Module (db.py)
-----------------------
This module manages all persistent storage for the chatbot using Python's built-in sqlite3.
It stores conversations, individual chat messages, user profiles (such as remembered names),
and provides statistics and history retrieval.

Why SQLite?
It requires zero setup or external database server, stores everything in a single local
file (chatbot.db), and runs seamlessly offline for project demonstrations.
"""

import os
import sqlite3
from datetime import date, datetime, timedelta

# Resolve absolute path to ensure database file stays in the project directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "chatbot.db")


class ConversationOwnershipError(ValueError):
    """Raised when a conversation ID is already owned by another account."""


class ClosingConnection(sqlite3.Connection):
    """Commit or roll back the current transaction, then release the database handle."""

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            return super().__exit__(exc_type, exc_value, traceback)
        finally:
            self.close()


def get_db_connection():
    """
    Creates and returns a connection to the SQLite database.
    Configures foreign keys and Row factory for dictionary-like column access.
    """
    conn = sqlite3.connect(DB_PATH, factory=ClosingConnection)
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """
    Initializes the database schema if tables do not already exist.
    Creates:
      1. conversations: tracks chat sessions
      2. messages: tracks individual user and bot messages with metadata
      3. user_profile: stores persistent user details like extracted name and last discussed topic
    """
    with get_db_connection() as conn:
        cursor = conn.cursor()

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS accounts (
                user_id TEXT PRIMARY KEY,
                username TEXT NOT NULL COLLATE NOCASE UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )

        # Conversations table
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                title TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )

        # Messages table
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                sender TEXT NOT NULL CHECK(sender IN ('user', 'bot')),
                message_text TEXT NOT NULL,
                intent TEXT,
                topic TEXT,
                confidence REAL,
                similarity REAL,
                is_unanswered INTEGER DEFAULT 0,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (conversation_id) REFERENCES conversations (id) ON DELETE CASCADE
            )
            """
        )

        # User profile table for memory
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS user_profile (
                user_id TEXT PRIMARY KEY,
                name TEXT,
                last_topic TEXT,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )

        conn.commit()


def create_account(user_id, username, password_hash):
    """Create an account, returning False if its username is already registered."""
    with get_db_connection() as conn:
        try:
            conn.execute(
                "INSERT INTO accounts (user_id, username, password_hash) VALUES (?, ?, ?)",
                (user_id, username, password_hash),
            )
        except sqlite3.IntegrityError:
            return False
        conn.commit()
        return True


def get_account_by_username(username):
    """Find an account by its case-insensitive username."""
    with get_db_connection() as conn:
        row = conn.execute(
            """
            SELECT user_id, username, password_hash
            FROM accounts
            WHERE username = ? COLLATE NOCASE
            """,
            (username,),
        ).fetchone()
        return dict(row) if row else None


def save_message(
    user_id,
    conversation_id,
    sender,
    text,
    intent=None,
    topic=None,
    confidence=None,
    similarity=None,
    is_unanswered=False,
):
    """
    Saves a single message (from user or bot) to the database.
    Automatically creates the conversation record if it does not yet exist.
    """
    with get_db_connection() as conn:
        cursor = conn.cursor()

        # Ensure conversation exists
        cursor.execute(
            "SELECT id, user_id FROM conversations WHERE id = ?", (conversation_id,)
        )
        row = cursor.fetchone()
        if row and row["user_id"] != user_id:
            raise ConversationOwnershipError("Conversation does not belong to this user.")

        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        if not row:
            # Generate a title from the first message
            title = text[:36] + ("..." if len(text) > 36 else "") if text else "New Conversation"
            cursor.execute(
                """
                INSERT INTO conversations (id, user_id, title, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (conversation_id, user_id, title, now, now),
            )
        else:
            # Update the conversation timestamp
            cursor.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (now, conversation_id),
            )

        # Insert the message
        cursor.execute(
            """
            INSERT INTO messages (
                conversation_id, user_id, sender, message_text,
                intent, topic, confidence, similarity, is_unanswered, timestamp
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                conversation_id,
                user_id,
                sender,
                text,
                intent,
                topic,
                confidence,
                similarity,
                1 if is_unanswered else 0,
                now,
            ),
        )
        conn.commit()


def get_history(user_id, search_query=None):
    """
    Retrieves all conversations for a user grouped by date label.
    Supports optional keyword search inside message texts.
    Returns a dictionary of { "Date Label": [ {conversation_summary}, ... ] }.
    """
    with get_db_connection() as conn:
        cursor = conn.cursor()

        if search_query:
            query = """
                SELECT DISTINCT c.id, c.title, c.created_at, c.updated_at,
                       COUNT(m.id) as message_count
                FROM conversations c
                JOIN messages m ON c.id = m.conversation_id
                WHERE c.user_id = ? AND m.message_text LIKE ?
                GROUP BY c.id
                ORDER BY c.updated_at DESC
            """
            cursor.execute(query, (user_id, f"%{search_query}%"))
        else:
            query = """
                SELECT c.id, c.title, c.created_at, c.updated_at,
                       COUNT(m.id) as message_count
                FROM conversations c
                LEFT JOIN messages m ON c.id = m.conversation_id
                WHERE c.user_id = ?
                GROUP BY c.id
                ORDER BY c.updated_at DESC
            """
            cursor.execute(query, (user_id,))

        rows = cursor.fetchall()

    grouped = {}
    today_str = datetime.now().strftime("%Y-%m-%d")

    for row in rows:
        conv_date = row["updated_at"][:10]
        if conv_date == today_str:
            date_label = "Today"
        else:
            try:
                date_label = datetime.strptime(conv_date, "%Y-%m-%d").strftime("%B %d, %Y")
            except Exception:
                date_label = conv_date

        if date_label not in grouped:
            grouped[date_label] = []

        grouped[date_label].append(
            {
                "id": row["id"],
                "title": row["title"],
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
                "message_count": row["message_count"],
            }
        )

    return grouped


def get_conversation_messages(conversation_id, user_id):
    """
    Fetches all messages belonging to a given conversation, ordered chronologically.
    """
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT id, conversation_id, user_id, sender, message_text,
                   intent, topic, confidence, similarity, is_unanswered, timestamp
            FROM messages
            WHERE conversation_id = ? AND user_id = ?
            ORDER BY timestamp ASC, id ASC
            """,
            (conversation_id, user_id),
        )
        rows = cursor.fetchall()
        return [dict(row) for row in rows]


def delete_conversation(conversation_id, user_id):
    """
    Deletes a single conversation and all its associated messages.
    """
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "DELETE FROM messages WHERE conversation_id = ? AND user_id = ?",
            (conversation_id, user_id),
        )
        cursor.execute(
            "DELETE FROM conversations WHERE id = ? AND user_id = ?",
            (conversation_id, user_id),
        )
        deleted = cursor.rowcount > 0
        conn.commit()
        return deleted


def clear_all_history(user_id):
    """
    Clears all conversations and messages for a given user.
    """
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM messages WHERE user_id = ?", (user_id,))
        cursor.execute("DELETE FROM conversations WHERE user_id = ?", (user_id,))
        conn.commit()


def get_stats(user_id):
    """
    Calculates per-user interaction statistics for the History and Analytics tabs.
    """
    with get_db_connection() as conn:
        cursor = conn.cursor()

        # Total conversations
        cursor.execute(
            "SELECT COUNT(*) as total_chats FROM conversations WHERE user_id = ?",
            (user_id,),
        )
        total_chats = cursor.fetchone()["total_chats"]

        # Total messages
        cursor.execute(
            "SELECT COUNT(*) as total_messages FROM messages WHERE user_id = ?",
            (user_id,),
        )
        total_messages = cursor.fetchone()["total_messages"]

        cursor.execute(
            """
            SELECT COUNT(*) as total_user_messages,
                   COALESCE(SUM(is_unanswered), 0) as unanswered_questions
            FROM messages
            WHERE user_id = ? AND sender = 'user'
            """,
            (user_id,),
        )
        interaction_row = cursor.fetchone()
        total_user_messages = interaction_row["total_user_messages"]
        unanswered_questions = interaction_row["unanswered_questions"]

        cursor.execute(
            """
            SELECT topic, COUNT(*) as count
            FROM messages
            WHERE user_id = ? AND sender = 'user' AND topic IS NOT NULL AND topic != ''
            GROUP BY topic
            ORDER BY count DESC, topic COLLATE NOCASE ASC
            LIMIT 5
            """,
            (user_id,),
        )
        topics = [dict(row) for row in cursor.fetchall()]

        cursor.execute(
            """
            SELECT intent, COUNT(*) as count
            FROM messages
            WHERE user_id = ? AND sender = 'user' AND intent IS NOT NULL AND intent != ''
            GROUP BY intent
            ORDER BY count DESC, intent COLLATE NOCASE ASC
            """,
            (user_id,),
        )
        intents = [dict(row) for row in cursor.fetchall()]

        cursor.execute(
            """
            SELECT message_text as question, COUNT(*) as count
            FROM messages
            WHERE user_id = ? AND sender = 'user' AND is_unanswered = 1
            GROUP BY message_text
            ORDER BY count DESC, question COLLATE NOCASE ASC
            LIMIT 5
            """,
            (user_id,),
        )
        unanswered = [dict(row) for row in cursor.fetchall()]

        end_date = date.today()
        start_date = end_date - timedelta(days=13)
        cursor.execute(
            """
            SELECT date(timestamp) as activity_date,
                   COUNT(*) as user_messages,
                   COALESCE(SUM(is_unanswered), 0) as unanswered
            FROM messages
            WHERE user_id = ? AND sender = 'user'
              AND date(timestamp) BETWEEN ? AND ?
            GROUP BY date(timestamp)
            """,
            (user_id, start_date.isoformat(), end_date.isoformat()),
        )
        activity_by_date = {
            row["activity_date"]: {
                "user_messages": row["user_messages"],
                "unanswered": row["unanswered"],
            }
            for row in cursor.fetchall()
        }

    daily_activity = []
    for day_offset in range(14):
        activity_date = start_date + timedelta(days=day_offset)
        counts = activity_by_date.get(activity_date.isoformat(), {})
        daily_activity.append(
            {
                "date": activity_date.isoformat(),
                "user_messages": counts.get("user_messages", 0),
                "unanswered": counts.get("unanswered", 0),
            }
        )

    return {
        "total_chats": total_chats,
        "total_messages": total_messages,
        "total_user_messages": total_user_messages,
        "unanswered_questions": unanswered_questions,
        "unanswered_rate": (
            unanswered_questions / total_user_messages if total_user_messages else 0
        ),
        "most_asked_topic": topics[0]["topic"] if topics else "None yet",
        "topics": topics,
        "intents": intents,
        "unanswered": unanswered,
        "daily_activity": daily_activity,
    }


def get_user_profile(user_id):
    """
    Retrieves the memory profile (name, last discussed topic) for a user.
    """
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT user_id, name, last_topic FROM user_profile WHERE user_id = ?",
            (user_id,),
        )
        row = cursor.fetchone()
        if row:
            return dict(row)
        return {"user_id": user_id, "name": None, "last_topic": None}


def set_user_name(user_id, name):
    """
    Stores or updates the user's name in their profile.
    """
    with get_db_connection() as conn:
        cursor = conn.cursor()
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cursor.execute(
            """
            INSERT INTO user_profile (user_id, name, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET name = excluded.name, updated_at = excluded.updated_at
            """,
            (user_id, name, now),
        )
        conn.commit()


def set_user_last_topic(user_id, topic):
    """
    Stores or updates the last discussed domain topic for follow-up questions.
    """
    with get_db_connection() as conn:
        cursor = conn.cursor()
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cursor.execute(
            """
            INSERT INTO user_profile (user_id, last_topic, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET last_topic = excluded.last_topic, updated_at = excluded.updated_at
            """,
            (user_id, topic, now),
        )
        conn.commit()


def get_last_user_questions(user_id, limit=3):
    """
    Returns the user's most recent questions from the database.
    Used for answering memory queries like 'what did I ask before?'.
    """
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT message_text, timestamp
            FROM messages
            WHERE user_id = ? AND sender = 'user'
            ORDER BY id DESC
            LIMIT ?
            """,
            (user_id, limit + 1),  # query +1 to exclude the current memory query itself
        )
        rows = cursor.fetchall()
        return [dict(r) for r in rows]


# Initialize schema immediately on module import
init_db()
