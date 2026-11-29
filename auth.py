import hashlib
import hmac
import json
import os
import sqlite3
from contextlib import contextmanager

DB_PATH = "users.db"
PBKDF2_ITERATIONS = 200_000


class EmailAlreadyRegistered(Exception):
    pass


class InvalidCredentials(Exception):
    pass


@contextmanager
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()

def init_db():
    with get_db() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                name          TEXT NOT NULL,
                email         TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                salt          TEXT NOT NULL,
                created_at    TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_threads (
                thread_id  TEXT PRIMARY KEY,
                user_id    INTEGER NOT NULL,
                title      TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users(id)
            )
            """
        )


def hash_password(password: str, salt: bytes) -> str:
    return hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS
    ).hex()


def register_user(name: str, email: str, password: str) -> dict:
    email = email.strip().lower()
    salt = os.urandom(16)
    pw_hash = hash_password(password, salt)

    try:
        with get_db() as conn:
            cursor = conn.execute(
                "INSERT INTO users (name, email, password_hash, salt) VALUES (?, ?, ?, ?)",
                (name.strip(), email, pw_hash, salt.hex()),
            )
            user_id = cursor.lastrowid
            return {
                "user_id": str(user_id),
                "name": name.strip(),
                "email": email,
            }
    except sqlite3.IntegrityError:
        raise EmailAlreadyRegistered(email)


def login_user(email: str, password: str) -> dict:
    email = email.strip().lower()

    with get_db() as conn:
        user = conn.execute(
            "SELECT * FROM users WHERE email = ?", (email,)
        ).fetchone()

    if user is None:
        raise InvalidCredentials()

    attempt = hash_password(password, bytes.fromhex(user["salt"]))
    if not hmac.compare_digest(attempt, user["password_hash"]):
        raise InvalidCredentials()

    return {
        "user_id": str(user["id"]),
        "name": user["name"],
        "email": user["email"],
    }