"""
SQLite database for CardioPredict.

The database file is created automatically at webapp/instance/cardiopredict.db
the first time the website starts. Tables:
    users        - doctors / admins who can log in
    predictions  - every prediction made, with patient details and model outputs
    messages     - messages sent through the Contact page
"""
import sqlite3
from datetime import datetime
from pathlib import Path

from flask import g
from werkzeug.security import check_password_hash, generate_password_hash

INSTANCE_DIR = Path(__file__).resolve().parent / "instance"
DB_PATH = INSTANCE_DIR / "cardiopredict.db"

DEFAULT_ADMIN = {"username": "admin", "password": "admin123", "full_name": "Administrator"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    username      TEXT    NOT NULL UNIQUE,
    password_hash TEXT    NOT NULL,
    full_name     TEXT    NOT NULL,
    role          TEXT    NOT NULL DEFAULT 'doctor',     -- 'admin' or 'doctor'
    created_at    TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS predictions (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id       INTEGER REFERENCES users(id),
    patient_name  TEXT    NOT NULL,
    patient_code  TEXT,
    phone         TEXT,
    notes         TEXT,
    age REAL, sex INTEGER, cp INTEGER, trestbps REAL, chol REAL, fbs INTEGER,
    restecg INTEGER, thalach REAL, exang INTEGER, oldpeak REAL, slope INTEGER,
    ca INTEGER, thal INTEGER,
    svm_prob      REAL,
    rf_prob       REAL,
    lr_prob       REAL,
    votes         INTEGER,
    avg_prob      REAL,
    risk_level    TEXT,
    result        INTEGER,                                -- 1 = disease likely
    created_at    TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL,
    email       TEXT NOT NULL,
    subject     TEXT,
    message     TEXT NOT NULL,
    is_read     INTEGER NOT NULL DEFAULT 0,
    created_at  TEXT NOT NULL
);
"""

FEATURE_COLUMNS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
                   "exang", "oldpeak", "slope", "ca", "thal"]


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
        g.db.execute("PRAGMA foreign_keys = ON")
    return g.db


def close_db(_exc=None):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db():
    """Create tables and the default admin account if they do not exist."""
    INSTANCE_DIR.mkdir(exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.executescript(SCHEMA)
    if con.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0:
        con.execute(
            "INSERT INTO users (username, password_hash, full_name, role, created_at) "
            "VALUES (?, ?, ?, 'admin', ?)",
            (DEFAULT_ADMIN["username"], generate_password_hash(DEFAULT_ADMIN["password"]),
             DEFAULT_ADMIN["full_name"], now()))
    con.commit()
    con.close()


# ------------------------------------------------------------------ users
def get_user(user_id):
    return get_db().execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()


def authenticate(username, password):
    row = get_db().execute("SELECT * FROM users WHERE username = ?",
                           (username.strip().lower(),)).fetchone()
    if row and check_password_hash(row["password_hash"], password):
        return row
    return None


def create_user(username, password, full_name, role="doctor"):
    db = get_db()
    try:
        db.execute("INSERT INTO users (username, password_hash, full_name, role, created_at) "
                   "VALUES (?, ?, ?, ?, ?)",
                   (username.strip().lower(), generate_password_hash(password),
                    full_name.strip(), role, now()))
        db.commit()
        return True
    except sqlite3.IntegrityError:
        return False


def list_users():
    return get_db().execute(
        "SELECT u.*, (SELECT COUNT(*) FROM predictions p WHERE p.user_id = u.id) AS n "
        "FROM users u ORDER BY u.id").fetchall()


# ------------------------------------------------------------------ predictions
def save_prediction(user_id, patient, values, result):
    probs = {m["name"]: m["prob"] for m in result["models"]}
    cols = (["user_id", "patient_name", "patient_code", "phone", "notes"] + FEATURE_COLUMNS
            + ["svm_prob", "rf_prob", "lr_prob", "votes", "avg_prob", "risk_level",
               "result", "created_at"])
    vals = ([user_id, patient["patient_name"], patient["patient_code"], patient["phone"],
             patient["notes"]] + [values[c] for c in FEATURE_COLUMNS]
            + [probs["SVM"], probs["Random Forest"], probs["Logistic Regression"],
               result["votes"], result["avg"], result["level"], int(result["disease"]), now()])
    db = get_db()
    cur = db.execute(f"INSERT INTO predictions ({', '.join(cols)}) "
                     f"VALUES ({', '.join('?' * len(cols))})", vals)
    db.commit()
    return cur.lastrowid


def get_prediction(pid):
    return get_db().execute(
        "SELECT p.*, u.full_name AS doctor FROM predictions p "
        "LEFT JOIN users u ON u.id = p.user_id WHERE p.id = ?", (pid,)).fetchone()


def search_predictions(q="", result="", limit=None):
    sql = ("SELECT p.*, u.full_name AS doctor FROM predictions p "
           "LEFT JOIN users u ON u.id = p.user_id WHERE 1 = 1")
    args = []
    if q:
        sql += " AND (p.patient_name LIKE ? OR p.patient_code LIKE ? OR p.phone LIKE ?)"
        args += [f"%{q}%"] * 3
    if result in ("0", "1"):
        sql += " AND p.result = ?"
        args.append(int(result))
    sql += " ORDER BY p.id DESC"
    if limit:
        sql += f" LIMIT {int(limit)}"
    return get_db().execute(sql, args).fetchall()


def delete_prediction(pid):
    db = get_db()
    db.execute("DELETE FROM predictions WHERE id = ?", (pid,))
    db.commit()


def dashboard_stats():
    db = get_db()
    one = lambda sql, *a: db.execute(sql, a).fetchone()[0]
    total = one("SELECT COUNT(*) FROM predictions")
    stats = {
        "total": total,
        "disease": one("SELECT COUNT(*) FROM predictions WHERE result = 1"),
        "today": one("SELECT COUNT(*) FROM predictions WHERE date(created_at) = date('now','localtime')"),
        "avg_prob": one("SELECT AVG(avg_prob) FROM predictions") or 0,
        "levels": {lvl: one("SELECT COUNT(*) FROM predictions WHERE risk_level = ?", lvl)
                   for lvl in ("Low", "Moderate", "High")},
        "unread": one("SELECT COUNT(*) FROM messages WHERE is_read = 0"),
        "users": one("SELECT COUNT(*) FROM users"),
    }
    stats["healthy"] = total - stats["disease"]
    # predictions per day for the last 14 days
    rows = db.execute(
        "SELECT date(created_at) AS d, COUNT(*) AS n, SUM(result) AS pos FROM predictions "
        "WHERE date(created_at) >= date('now','localtime','-13 days') GROUP BY d").fetchall()
    stats["daily"] = {r["d"]: (r["n"], r["pos"] or 0) for r in rows}
    # agreement between models
    stats["agree"] = one("SELECT COUNT(*) FROM predictions WHERE votes IN (0, 3)")
    return stats


# ------------------------------------------------------------------ messages
def save_message(name, email, subject, message):
    db = get_db()
    db.execute("INSERT INTO messages (name, email, subject, message, created_at) "
               "VALUES (?, ?, ?, ?, ?)", (name, email, subject, message, now()))
    db.commit()


def list_messages():
    return get_db().execute("SELECT * FROM messages ORDER BY id DESC").fetchall()


def mark_messages_read():
    db = get_db()
    db.execute("UPDATE messages SET is_read = 1")
    db.commit()


def delete_message(mid):
    db = get_db()
    db.execute("DELETE FROM messages WHERE id = ?", (mid,))
    db.commit()
