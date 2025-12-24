import sqlite3
import numpy as np


def save_face(name, encoding):
    conn = sqlite3.connect("faces.db")
    cursor = conn.cursor()

    encoding_blob = encoding.tobytes()

    cursor.execute(
        "INSERT INTO faces (name, encoding) VALUES (?, ?)",
        (name, encoding_blob)
    )

    conn.commit()
    conn.close()


def load_faces():
    conn = sqlite3.connect("faces.db")
    cursor = conn.cursor()

    cursor.execute("SELECT name, encoding FROM faces")
    rows = cursor.fetchall()

    conn.close()

    names = []
    encodings = []

    for name, encoding_blob in rows:
        encoding = np.frombuffer(encoding_blob, dtype=np.float64)
        names.append(name)
        encodings.append(encoding)

    return encodings, names