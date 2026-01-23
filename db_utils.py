import sqlite3
import pickle
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_NAME = os.path.join(BASE_DIR, "faces.db")


def create_table():
    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS faces (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            encoding BLOB NOT NULL
        )
    """)

    conn.commit()
    conn.close()


def save_face(name, encoding):
    create_table()

    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute(
        "INSERT INTO faces (name, encoding) VALUES (?, ?)",
        (name, pickle.dumps(encoding))
    )

    conn.commit()
    conn.close()


def load_faces():
    create_table()

    conn = sqlite3.connect(DB_NAME)
    cursor = conn.cursor()

    cursor.execute("SELECT name, encoding FROM faces")
    rows = cursor.fetchall()
    conn.close()

    names = []
    encodings = []

    for name, encoding_blob in rows:
        names.append(name)
        encodings.append(pickle.loads(encoding_blob))

    return names, encodings
