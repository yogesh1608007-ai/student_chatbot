"""
database.py
-----------
Handles all SQLite database operations for the chatbot.

Why SQLite: it needs no separate server (unlike MySQL/PostgreSQL), stores
everything in a single .db file, and is built into Python's standard
library via sqlite3 -- perfect for a small college project.

Depends on: nothing else in the project (app.py calls the functions here).
"""

import sqlite3
from datetime import datetime

DB_PATH = "database/chatbot.db"


def get_connection():
    """Opens (and implicitly creates, if missing) the SQLite database file."""
    return sqlite3.connect(DB_PATH, check_same_thread=False)


def init_db():
    """
    Creates the 'chats' table if it doesn't already exist.
    Called once when the app starts.

    Columns:
      id             INTEGER PRIMARY KEY -> auto-incrementing unique chat ID
      user_name      TEXT                -> optional, student's name if given
      user_question  TEXT                -> what the student typed
      predicted_intent TEXT              -> what the ML model predicted
      bot_response   TEXT                -> what we replied
      confidence     REAL                -> model's confidence (0 to 1)
      feedback       TEXT                -> optional 'up'/'down' from student
      timestamp      TEXT                -> when the chat happened
    """
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS chats (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_name TEXT,
            user_question TEXT NOT NULL,
            predicted_intent TEXT,
            bot_response TEXT,
            confidence REAL,
            feedback TEXT,
            timestamp TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()


def log_chat(user_question, predicted_intent, bot_response, confidence, user_name=None):
    """
    INSERT a new row every time the chatbot answers a question.
    Returns the new row's id so the UI can attach feedback to it later.
    """
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO chats (user_name, user_question, predicted_intent,
                            bot_response, confidence, timestamp)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (
        user_name,
        user_question,
        predicted_intent,
        bot_response,
        confidence,
        datetime.now().isoformat(timespec="seconds"),
    ))
    conn.commit()
    chat_id = cursor.lastrowid
    conn.close()
    return chat_id


def update_feedback(chat_id, feedback):
    """UPDATE an existing row with 'up' or 'down' feedback from the student."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("UPDATE chats SET feedback = ? WHERE id = ?", (feedback, chat_id))
    conn.commit()
    conn.close()


def get_recent_chats(limit=10):
    """SELECT the most recent N chats, newest first. Used by the sidebar stats."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT id, user_question, predicted_intent, timestamp
        FROM chats ORDER BY id DESC LIMIT ?
    """, (limit,))
    rows = cursor.fetchall()
    conn.close()
    return rows


def get_stats():
    """
    Returns simple aggregate statistics for the admin/stats view:
    total chats and the most frequently asked-about intent.
    """
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT COUNT(*) FROM chats")
    total_chats = cursor.fetchone()[0]

    cursor.execute("""
        SELECT predicted_intent, COUNT(*) as cnt
        FROM chats
        WHERE predicted_intent IS NOT NULL AND predicted_intent != 'fallback'
        GROUP BY predicted_intent
        ORDER BY cnt DESC
        LIMIT 5
    """)
    top_intents = cursor.fetchall()

    conn.close()
    return {"total_chats": total_chats, "top_intents": top_intents}


if __name__ == "__main__":
    # Quick manual test: run "python3 database.py"
    init_db()
    cid = log_chat("What is the semester fee?", "fee_query",
                    "The semester fee is around ₹45,000.", 0.91)
    print("Inserted chat id:", cid)
    print("Recent chats:", get_recent_chats())
    print("Stats:", get_stats())
