import sqlite3
from contextlib import closing
from datetime import datetime

import pandas as pd

import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS students(
    id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT UNIQUE NOT NULL);
CREATE TABLE IF NOT EXISTS sessions(
    id INTEGER PRIMARY KEY AUTOINCREMENT, course TEXT NOT NULL,
    started_at TEXT NOT NULL, ended_at TEXT);
CREATE TABLE IF NOT EXISTS attendance(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES sessions(id),
    student_id INTEGER NOT NULL REFERENCES students(id),
    timestamp TEXT NOT NULL, confidence REAL, model_votes TEXT,
    UNIQUE(session_id, student_id));
CREATE TABLE IF NOT EXISTS unknown_log(
    id INTEGER PRIMARY KEY AUTOINCREMENT, session_id INTEGER,
    timestamp TEXT NOT NULL, confidence REAL, snapshot TEXT);
"""


def _now():
    return datetime.now().isoformat(timespec="seconds")


def _connect():
    con = sqlite3.connect(config.DB_FILE)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys=ON")
    return con


def init():
    with closing(_connect()) as con, con:
        con.executescript(SCHEMA)


def sync_students(names):
    with closing(_connect()) as con, con:
        con.executemany("INSERT OR IGNORE INTO students(name) VALUES(?)", [(n,) for n in names])


def start_session(course):
    with closing(_connect()) as con, con:
        return con.execute("INSERT INTO sessions(course, started_at) VALUES(?,?)",
                           (course, _now())).lastrowid


def end_session(session_id):
    with closing(_connect()) as con, con:
        con.execute("UPDATE sessions SET ended_at=? WHERE id=?", (_now(), session_id))


def mark_attendance(session_id, name, confidence, votes=""):
    """Returns True only the first time a student is marked in this session."""
    with closing(_connect()) as con, con:
        con.execute("INSERT OR IGNORE INTO students(name) VALUES(?)", (name,))
        sid = con.execute("SELECT id FROM students WHERE name=?", (name,)).fetchone()["id"]
        cur = con.execute(
            "INSERT OR IGNORE INTO attendance(session_id, student_id, timestamp, confidence, model_votes)"
            " VALUES(?,?,?,?,?)", (session_id, sid, _now(), float(confidence), votes))
        return cur.rowcount == 1


def log_unknown(session_id, confidence, snapshot=""):
    with closing(_connect()) as con, con:
        con.execute("INSERT INTO unknown_log(session_id, timestamp, confidence, snapshot) VALUES(?,?,?,?)",
                    (session_id, _now(), float(confidence), str(snapshot)))


def _df(sql, params=()):
    with closing(_connect()) as con:
        return pd.read_sql_query(sql, con, params=params)


def list_sessions():
    return _df("""SELECT s.id, s.course, s.started_at, s.ended_at, COUNT(a.id) AS present
                  FROM sessions s LEFT JOIN attendance a ON a.session_id = s.id
                  GROUP BY s.id ORDER BY s.id DESC""")


def students_df():
    return _df("SELECT id, name FROM students ORDER BY name")


def attendance_df(session_id):
    return _df("""SELECT st.name AS student, a.timestamp, ROUND(a.confidence,3) AS confidence,
                         a.model_votes FROM attendance a JOIN students st ON st.id = a.student_id
                  WHERE a.session_id = ? ORDER BY a.timestamp""", (int(session_id),))


def all_attendance_df():
    return _df("""SELECT a.session_id, st.name AS student, a.timestamp FROM attendance a
                  JOIN students st ON st.id = a.student_id""")


def unknown_df(session_id=None):
    if session_id is None:
        return _df("SELECT * FROM unknown_log ORDER BY id DESC")
    return _df("SELECT * FROM unknown_log WHERE session_id=? ORDER BY id DESC", (int(session_id),))
