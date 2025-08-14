# history_db.py

import sqlite3
from datetime import datetime


def init_db(db_path="wrinkle_history.db"):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS wrinkle_scores (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            image_path TEXT,
            score REAL NOT NULL,
            timestamp TEXT NOT NULL
        )
    """
    )
    conn.commit()
    conn.close()


def insert_score(user_id, image_path, score, db_path="wrinkle_history.db"):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    timestamp = datetime.now().isoformat()
    cursor.execute(
        """
        INSERT INTO wrinkle_scores (user_id, image_path, score, timestamp)
        VALUES (?, ?, ?, ?)
    """,
        (user_id, image_path, score, timestamp),
    )
    conn.commit()
    conn.close()


def get_user_scores(user_id, db_path="wrinkle_history.db"):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT timestamp, score FROM wrinkle_scores
        WHERE user_id = ?
        ORDER BY timestamp
    """,
        (user_id,),
    )
    results = cursor.fetchall()
    conn.close()
    return results
