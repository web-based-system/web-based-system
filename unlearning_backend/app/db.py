"""SQLite 저장소. 스키마는 SCHEMA 하나에 모두 정의합니다."""
import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone

from flask import current_app

SCHEMA = """
CREATE TABLE IF NOT EXISTS splits (
    id TEXT PRIMARY KEY,
    dataset TEXT NOT NULL,
    seed INTEGER NOT NULL,
    source TEXT NOT NULL,              -- torchvision | synthetic
    config TEXT NOT NULL,              -- JSON: 분할 크기 설정
    counts TEXT NOT NULL,              -- JSON: 집합별/클래스별 개수
    files TEXT NOT NULL,               -- JSON: 생성된 파일 경로
    content_hash TEXT NOT NULL,        -- 분할 결과 해시(재현성 확인용)
    validation TEXT NOT NULL,          -- JSON: 자동 검증 결과
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS deletion_requests (
    id TEXT PRIMARY KEY,
    split_id TEXT NOT NULL REFERENCES splits(id),
    scenario TEXT NOT NULL,            -- S1 | S2
    seed INTEGER NOT NULL,
    target_class INTEGER,
    counts TEXT NOT NULL,
    files TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    validation TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS models (
    id TEXT PRIMARY KEY,
    name TEXT,
    kind TEXT NOT NULL,                -- base | student | improved ...
    split_id TEXT,
    deletion_request_id TEXT,
    config TEXT NOT NULL,
    status TEXT NOT NULL,              -- queued | running | succeeded | failed
    job_id TEXT,
    checkpoint_path TEXT,
    config_hash TEXT,
    metrics TEXT,
    mock INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS experiments (
    id TEXT PRIMARY KEY,
    name TEXT,
    split_id TEXT NOT NULL,
    deletion_request_id TEXT NOT NULL,
    base_model_id TEXT,
    schedule TEXT NOT NULL,            -- early | late
    seed INTEGER NOT NULL,
    config TEXT NOT NULL,
    status TEXT NOT NULL,
    job_id TEXT,
    result TEXT,
    mock INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS training_history (
    experiment_id TEXT NOT NULL,
    run TEXT NOT NULL,                 -- 예: early / r_early
    step INTEGER NOT NULL,
    phase TEXT NOT NULL,               -- E | B_core | B_fill
    loss REAL, train_acc REAL, val_acc REAL, prediction_gap REAL,
    episode_images INTEGER NOT NULL DEFAULT 0,
    checkpoint INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (experiment_id, run, step)
);
CREATE TABLE IF NOT EXISTS unlearning_runs (
    id TEXT PRIMARY KEY,
    experiment_id TEXT NOT NULL,
    method TEXT NOT NULL,              -- M0..M4
    params TEXT NOT NULL,
    status TEXT NOT NULL,
    job_id TEXT,
    result TEXT,
    mock INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS metrics (
    experiment_id TEXT NOT NULL,
    unlearning_run_id TEXT,
    method TEXT NOT NULL,
    schedule TEXT,
    dataset TEXT,
    seed INTEGER,
    forget_acc REAL, retain_acc REAL, test_acc REAL,
    forget_loss REAL, retain_loss REAL, test_loss REAL,
    gap_forget REAL, gap_retain REAL, gap_test REAL,
    mia_auc REAL,
    runtime_sec REAL,
    grad_updates INTEGER,
    checkpoint_mb REAL,
    class_acc TEXT,                    -- JSON 배열(10)
    mock INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS holdout_runs (
    id TEXT PRIMARY KEY,
    split_id TEXT NOT NULL,
    model_id TEXT,
    unlearning_run_id TEXT,
    status TEXT NOT NULL,
    job_id TEXT,
    model_hash TEXT,
    config_hash TEXT,
    predictions_path TEXT,
    frozen_at TEXT,
    predicted_at TEXT,
    evaluated_at TEXT,
    evaluation TEXT,
    mock INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    type TEXT NOT NULL,                -- train | experiment | unlearning | holdout_predict
    target_id TEXT,
    status TEXT NOT NULL,              -- queued | running | succeeded | failed
    progress REAL NOT NULL DEFAULT 0,
    message TEXT,
    result TEXT,
    error TEXT,
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT
);
"""

JSON_COLUMNS = {"config", "counts", "files", "validation", "metrics", "result", "params",
                "class_acc", "evaluation"}

_lock = threading.Lock()


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_id(prefix):
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


def connect(path=None):
    conn = sqlite3.connect(path or current_app.config["DATABASE"], timeout=30, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_app(app):
    with sqlite3.connect(app.config["DATABASE"]) as conn:
        conn.executescript(SCHEMA)


def _decode(row):
    if row is None:
        return None
    d = dict(row)
    for k, v in d.items():
        if k in JSON_COLUMNS and isinstance(v, str):
            try:
                d[k] = json.loads(v)
            except ValueError:
                pass
        if k == "mock" and v is not None:
            d[k] = bool(v)
        if k == "checkpoint" and v is not None:
            d[k] = bool(v)
    return d


def _encode(values):
    return {k: (json.dumps(v, ensure_ascii=False) if k in JSON_COLUMNS and not isinstance(v, str) and v is not None else v)
            for k, v in values.items()}


def query(sql, args=(), one=False, db_path=None):
    with connect(db_path) as conn:
        rows = conn.execute(sql, args).fetchall()
    rows = [_decode(r) for r in rows]
    return (rows[0] if rows else None) if one else rows


def insert(table, values, db_path=None, replace=False):
    values = _encode(values)
    cols = ", ".join(values)
    marks = ", ".join("?" for _ in values)
    verb = "INSERT OR REPLACE" if replace else "INSERT"
    with _lock, connect(db_path) as conn:
        conn.execute(f"{verb} INTO {table} ({cols}) VALUES ({marks})", tuple(values.values()))


def insert_many(table, rows, db_path=None):
    if not rows:
        return
    rows = [_encode(r) for r in rows]
    cols = list(rows[0])
    sql = f"INSERT OR REPLACE INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)})"
    with _lock, connect(db_path) as conn:
        conn.executemany(sql, [tuple(r[c] for c in cols) for r in rows])


def update(table, id_, values, db_path=None):
    values = _encode(values)
    sets = ", ".join(f"{k} = ?" for k in values)
    with _lock, connect(db_path) as conn:
        conn.execute(f"UPDATE {table} SET {sets} WHERE id = ?", (*values.values(), id_))


def get(table, id_, db_path=None):
    return query(f"SELECT * FROM {table} WHERE id = ?", (id_,), one=True, db_path=db_path)
