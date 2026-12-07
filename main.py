import asyncio
import hmac
import io
import json
import logging
import os
import threading
import uuid
from datetime import datetime, timezone
from typing import Any

import joblib
import numpy as np
import psycopg
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from pydantic import BaseModel
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("texworld-anticheat")

DATABASE_URL = os.getenv("DATABASE_URL", "").strip()
API_KEY = os.getenv("OCULUSAI_API_KEY", "").strip()
DATASET_KEY = os.getenv("OCULUSAI_DATASET_KEY", "").strip()
PUBLIC_API_URL = os.getenv("PUBLIC_API_URL", "").rstrip("/")
MODEL_ID = "texworld-untrained"
MODEL: Any = None
MODEL_INFO: dict[str, Any] = {"trained": False, "samples": 0}
MODEL_LOCK = threading.RLock()

# Exact OculusAI 2.12.0 FeatureSchemas.names(6) order.
AIM_COLUMNS = [
    "scale_vs_baseline", "yaw_std_rel", "pitch_mean_rel", "pitch_std_rel",
    "yaw_accel_rel", "pitch_accel_rel", "pitch_span_rel", "smoothness",
    "snap_ratio", "zero_ratio", "axis_correlation", "quanta_per_tick",
    "quantum_error", "aim_error_mean", "aim_error_std", "aim_error_min",
]
HIT_COLUMNS = [
    "crit_rate", "crit_share", "crit_streak_share", "crit_fall_mean",
    "crit_fall_min", "crit_air_ticks_mean", "crit_air_ticks_std",
    "crit_air_ticks_mode_share", "crit_fall_quantum_error",
    "crit_impossible_ratio", "crit_aim_error_delta", "hit_interval_mean",
    "hit_interval_std", "sprint_release_share",
]
FEATURE_NAMES = (
    AIM_COLUMNS + HIT_COLUMNS
    + [name + "_run_mean" for name in AIM_COLUMNS]
    + [name + "_run_std" for name in AIM_COLUMNS]
)
FEATURE_COUNT = len(FEATURE_NAMES)
FEATURE_VERSIONS = [6]
LABELS = {"legit", "cheater"}

app = FastAPI(
    title="TexWorld AntiCheat API",
    version="2.0.0",
    description="TexWorld service API for the OculusAI 2.12.0 Paper plugin."
)


def connect():
    if not DATABASE_URL:
        raise RuntimeError("DATABASE_URL is not configured")
    return psycopg.connect(
        DATABASE_URL,
        connect_timeout=10,
        prepare_threshold=None,
        row_factory=dict_row,
    )


def init_db():
    with connect() as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS samples (
                id BIGSERIAL PRIMARY KEY,
                label TEXT NOT NULL CHECK (label IN ('legit', 'cheater')),
                player TEXT,
                player_uuid TEXT,
                source TEXT,
                person TEXT,
                feature_version INTEGER NOT NULL,
                feature_names JSONB NOT NULL DEFAULT '[]'::jsonb,
                features JSONB NOT NULL,
                capture_id TEXT NOT NULL,
                row_index INTEGER NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                UNIQUE (capture_id, row_index)
            )
        """)
        con.execute("CREATE INDEX IF NOT EXISTS samples_label_idx ON samples(label)")
        con.execute("CREATE INDEX IF NOT EXISTS samples_uuid_idx ON samples(player_uuid)")
        con.execute("CREATE INDEX IF NOT EXISTS samples_version_idx ON samples(feature_version)")
        con.execute("""
            CREATE TABLE IF NOT EXISTS model_state (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                model_id TEXT NOT NULL,
                model_blob BYTEA NOT NULL,
                info JSONB NOT NULL,
                updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
        """)
        con.execute("""
            CREATE TABLE IF NOT EXISTS events (
                id BIGSERIAL PRIMARY KEY,
                kind TEXT NOT NULL,
                payload JSONB NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
        """)
        con.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                label TEXT,
                enabled BOOLEAN NOT NULL DEFAULT TRUE,
                created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
        """)


def require_config():
    missing = []
    if not DATABASE_URL:
        missing.append("DATABASE_URL")
    if not API_KEY:
        missing.append("OCULUSAI_API_KEY")
    if not DATASET_KEY:
        missing.append("OCULUSAI_DATASET_KEY")
    if missing:
        raise RuntimeError("Missing required environment variables: " + ", ".join(missing))


def check_key(value: str | None, dataset: bool = False):
    expected = DATASET_KEY if dataset else API_KEY
    if not expected:
        raise HTTPException(503, detail="API authentication is not configured")
    if value is None or not hmac.compare_digest(value, expected):
        raise HTTPException(403, detail="Invalid API key")


def load_model():
    global MODEL, MODEL_ID, MODEL_INFO
    with connect() as con:
        row = con.execute(
            "SELECT model_id, model_blob, info FROM model_state WHERE id = 1"
        ).fetchone()
    if not row:
        MODEL = None
        MODEL_ID = "texworld-untrained"
        MODEL_INFO = {"trained": False, "samples": 0}
        return
    MODEL = joblib.load(io.BytesIO(bytes(row["model_blob"])))
    MODEL_ID = row["model_id"]
    MODEL_INFO = dict(row["info"])
    log.info("Loaded model %s (%s samples)", MODEL_ID, MODEL_INFO.get("samples", "?"))


@app.on_event("startup")
async def startup():
    require_config()
    init_db()
    try:
        load_model()
    except Exception:
        log.exception("Could not load persisted model; service starts without a trained model")
    asyncio.create_task(database_keepalive())


async def database_keepalive():
    # Keep a free Supabase project from being treated as inactive while the game server is online.
    while True:
        await asyncio.sleep(6 * 60 * 60)
        try:
            with connect() as con:
                con.execute("SELECT 1")
        except Exception:
            log.exception("Database keepalive failed")


def flatten_features(features: Any) -> list[float]:
    if isinstance(features, dict):
        missing = [name for name in FEATURE_NAMES if name not in features]
        if missing:
            raise HTTPException(
                422,
                detail=f"missing {len(missing)} required v6 features: {', '.join(missing[:8])}",
            )
        values = [features[name] for name in FEATURE_NAMES]
    elif isinstance(features, list):
        values = features
    else:
        raise HTTPException(422, detail="features must be an object or array")
    try:
        vector = [float(value) for value in values]
    except (TypeError, ValueError):
        raise HTTPException(422, detail="features must contain numeric values")
    if len(vector) != FEATURE_COUNT:
        raise HTTPException(
            422, detail=f"OculusAI v6 requires {FEATURE_COUNT} features, received {len(vector)}"
        )
    if not np.all(np.isfinite(np.asarray(vector, dtype=np.float64))):
        raise HTTPException(422, detail="features contain NaN or infinity")
    return vector


def cheat_probability(model: Any, vector: list[float]) -> float:
    probabilities = model.predict_proba([vector])[0]
    classes = [str(label).lower() for label in model.classes_]
    if "cheater" not in classes:
        raise RuntimeError("Trained model has no cheater class")
    return float(probabilities[classes.index("cheater")])


@app.get("/")
def root():
    return {
        "name": "TexWorld AntiCheat API",
        "status": "ok",
        "version": "2.0.0",
        "dashboard": "/dashboard",
        "docs": "/docs",
    }


@app.get("/health")
def health():
    return {"ok": True, "service": "texworld-anticheat", "model_loaded": MODEL is not None}


@app.get("/status")
def status():
    with connect() as con:
        count = con.execute("SELECT COUNT(*) AS n FROM samples").fetchone()["n"]
    return {
        "ok": True,
        "model_id": MODEL_ID,
        "model_tier": "custom",
        "model_loaded": MODEL is not None,
        "samples": int(count),
        "trained": MODEL is not None,
        "feature_count": FEATURE_COUNT,
        "feature_version": 6,
    }


@app.post("/predict")
async def predict(request: Request, x_oculusai_key: str | None = Header(default=None)):
    check_key(x_oculusai_key)
    body = await request.json()
    if MODEL is None:
        return {"probability": 0.0, "model_id": MODEL_ID, "trained": False}
    expected_id = str(body.get("expected_model_id") or "")
    if expected_id and expected_id not in {"texworld-untrained", MODEL_ID}:
        raise HTTPException(409, detail="model changed; refresh plugin settings")
    vector = flatten_features(body.get("features"))
    with MODEL_LOCK:
        probability = cheat_probability(MODEL, vector)
    return {"probability": probability, "model_id": MODEL_ID, "trained": True}


@app.post("/predict/crystal")
async def predict_crystal(request: Request, x_oculusai_key: str | None = Header(default=None)):
    check_key(x_oculusai_key)
    return {"probability": 0.0, "model_id": MODEL_ID, "enabled": False}


@app.post("/predict/sentinel")
async def predict_sentinel(request: Request, x_oculusai_key: str | None = Header(default=None)):
    check_key(x_oculusai_key)
    return {"probability": 0.0, "model_id": MODEL_ID, "enabled": False}


@app.get("/plugin/dataset-access")
def dataset_access(x_oculusai_key: str | None = Header(default=None)):
    check_key(x_oculusai_key, dataset=True)
    return {"allowed": True}


@app.get("/plugin/settings")
def plugin_settings(
    players: int = 0,
    analysing: int = 0,
    x_oculusai_key: str | None = Header(default=None),
):
    check_key(x_oculusai_key)
    return {
        "allowed_models": [
            {"id": MODEL_ID, "command": "custom", "name": "TexWorld Neural", "allowed": True}
        ],
        "active_model_id": MODEL_ID,
        "active_model_choice": "custom",
        "active_model_name": "TexWorld Neural" if MODEL is not None else "Collecting data",
        "model_tier": "custom",
        "plan": "self-hosted",
        "feature_versions": FEATURE_VERSIONS,
        "predict_wants_ticks": False,
        "crystal_model": False,
        "sentinel_model": False,
        "model_demoted": False,
        "online_players": players,
        "analysed_players": analysing,
        "exclusions": [],
    }


@app.post("/plugin/model")
async def change_model(request: Request, x_oculusai_key: str | None = Header(default=None)):
    check_key(x_oculusai_key)
    return {
        "model_id": MODEL_ID,
        "model_choice": "custom",
        "model_name": "TexWorld Neural" if MODEL is not None else "Collecting data",
        "model_tier": "custom",
        "predict_wants_ticks": False,
    }


@app.post("/samples")
async def add_samples(request: Request, x_oculusai_key: str | None = Header(default=None)):
    check_key(x_oculusai_key, dataset=True)
    body = await request.json()
    label = str(body.get("label", "")).strip().lower()
    if label not in LABELS:
        raise HTTPException(422, detail="label must be 'legit' or 'cheater'")
    version = int(body.get("feature_version") or 0)
    if version != 6:
        raise HTTPException(422, detail="This service accepts OculusAI feature_version 6 only")
    rows = body.get("samples")
    if not isinstance(rows, list) or not rows:
        raise HTTPException(422, detail="samples must be a non-empty array")
    names = body.get("feature_names") or []
    if names and names != FEATURE_NAMES:
        raise HTTPException(422, detail="feature_names do not match OculusAI 2.12.0 v6 schema")
    capture_id = str(body.get("capture_id") or uuid.uuid4())
    player = str(body.get("player") or "")
    player_uuid = str(body.get("uuid") or "")
    source = str(body.get("source") or "plugin")
    person = str(body.get("person") or "")
    added = 0
    with connect() as con:
        for index, row in enumerate(rows):
            if not isinstance(row, list) or len(row) != FEATURE_COUNT:
                continue
            try:
                vector = [float(value) for value in row]
            except (TypeError, ValueError):
                continue
            if not np.all(np.isfinite(np.asarray(vector, dtype=np.float64))):
                continue
            result = con.execute(
                """
                INSERT INTO samples
                    (label, player, player_uuid, source, person, feature_version,
                     feature_names, features, capture_id, row_index)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                ON CONFLICT (capture_id, row_index) DO NOTHING
                """,
                (
                    label, player, player_uuid, source, person, version,
                    Jsonb(names or FEATURE_NAMES), Jsonb(vector), capture_id, index,
                ),
            )
            added += result.rowcount
    return {"ok": True, "added": added, "stored": added, "feature_names": FEATURE_COUNT}


@app.post("/samples/remove")
async def remove_samples(request: Request, x_oculusai_key: str | None = Header(default=None)):
    check_key(x_oculusai_key, dataset=True)
    body = await request.json()
    with connect() as con:
        result = con.execute(
            "DELETE FROM samples WHERE label=%s AND player_uuid=%s",
            (str(body.get("label", "")), str(body.get("uuid", ""))),
        )
    return {"ok": True, "removed": result.rowcount}


@app.post("/train")
def train(x_oculusai_key: str | None = Header(default=None)):
    global MODEL, MODEL_ID, MODEL_INFO
    check_key(x_oculusai_key, dataset=True)
    with connect() as con:
        rows = con.execute(
            """
            SELECT label, player_uuid, capture_id, features
            FROM samples
            WHERE feature_version = 6 AND label IN ('legit','cheater')
            ORDER BY id
            """
        ).fetchall()

    if len(rows) < 100:
        raise HTTPException(400, detail=f"Need at least 100 v6 samples; currently {len(rows)}")

    X = np.asarray([row["features"] for row in rows], dtype=np.float64)
    y = np.asarray([row["label"] for row in rows], dtype=str)
    groups = np.asarray([
        row["player_uuid"] or row["capture_id"] or str(i)
        for i, row in enumerate(rows)
    ], dtype=str)

    if set(y.tolist()) != LABELS:
        raise HTTPException(400, detail="Need both classes: legit and cheater")

    groups_by_class = {
        label: len(set(groups[y == label].tolist()))
        for label in ("legit", "cheater")
    }
    if min(groups_by_class.values()) < 2:
        raise HTTPException(
            400,
            detail=(
                "For a reliable player-separated test, collect at least 2 different player UUIDs "
                f"for each class. Current distinct players: {groups_by_class}"
            ),
        )

    splitter = GroupShuffleSplit(n_splits=40, test_size=0.33, random_state=42)
    split = None
    for train_idx, test_idx in splitter.split(X, y, groups):
        if set(y[train_idx].tolist()) == LABELS and set(y[test_idx].tolist()) == LABELS:
            split = (train_idx, test_idx)
            break
    if split is None:
        raise HTTPException(
            400,
            detail="Could not form a player-separated validation split. Add more distinct players per class.",
        )

    train_idx, test_idx = split
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    # Balance only the training partition; never rebalance the held-out test players.
    rng = np.random.default_rng(42)
    class_indices = [np.where(y_train == label)[0] for label in ("legit", "cheater")]
    target_count = max(len(indices) for indices in class_indices)
    balanced = np.concatenate([
        rng.choice(indices, size=target_count, replace=len(indices) < target_count)
        for indices in class_indices
    ])
    rng.shuffle(balanced)
    X_fit, y_fit = X_train[balanced], y_train[balanced]

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scaler", StandardScaler()),
        ("neural", MLPClassifier(
            hidden_layer_sizes=(96, 48),
            activation="relu",
            solver="adam",
            alpha=0.001,
            batch_size=min(64, max(16, len(X_fit) // 8)),
            learning_rate_init=0.001,
            max_iter=500,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=25,
            random_state=42,
        )),
    ])
    model.fit(X_fit, y_fit)
    predicted = model.predict(X_test)
    matrix = confusion_matrix(y_test, predicted, labels=["legit", "cheater"]).tolist()
    info = {
        "trained": True,
        "algorithm": "MLPClassifier",
        "samples": int(len(y)),
        "train_samples": int(len(train_idx)),
        "test_samples": int(len(test_idx)),
        "feature_count": FEATURE_COUNT,
        "feature_version": 6,
        "accuracy": float(accuracy_score(y_test, predicted)),
        "cheater_precision": float(precision_score(y_test, predicted, pos_label="cheater", zero_division=0)),
        "cheater_recall": float(recall_score(y_test, predicted, pos_label="cheater", zero_division=0)),
        "cheater_f1": float(f1_score(y_test, predicted, pos_label="cheater", zero_division=0)),
        "confusion_matrix_labels": ["legit", "cheater"],
        "confusion_matrix": matrix,
        "validation": "player-separated holdout",
        "distinct_players_by_class": groups_by_class,
        "iterations": int(model.named_steps["neural"].n_iter_),
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    model_id = "texworld-" + uuid.uuid4().hex[:10]
    blob = io.BytesIO()
    joblib.dump(model, blob, compress=3)
    with connect() as con:
        con.execute(
            """
            INSERT INTO model_state (id, model_id, model_blob, info, updated_at)
            VALUES (1, %s, %s, %s, NOW())
            ON CONFLICT (id) DO UPDATE SET
                model_id=EXCLUDED.model_id,
                model_blob=EXCLUDED.model_blob,
                info=EXCLUDED.info,
                updated_at=NOW()
            """,
            (model_id, blob.getvalue(), Jsonb(info)),
        )
    MODEL = model
    MODEL_ID = model_id
    MODEL_INFO = info
    log.info("Trained %s with %s samples; held-out F1 %.3f", model_id, len(y), info["cheater_f1"])
    return {"ok": True, "model_id": model_id, **info}


@app.get("/admin/summary")
def admin_summary(x_oculusai_key: str | None = Header(default=None)):
    check_key(x_oculusai_key, dataset=True)
    with connect() as con:
        grouped = con.execute(
            "SELECT label, COUNT(*) AS amount FROM samples GROUP BY label ORDER BY label"
        ).fetchall()
        players = con.execute(
            "SELECT label, COUNT(DISTINCT player_uuid) AS amount FROM samples GROUP BY label"
        ).fetchall()
        recent = con.execute(
            """
            SELECT label, player, player_uuid, source, feature_version, created_at
            FROM samples ORDER BY id DESC LIMIT 40
            """
        ).fetchall()
        total = con.execute("SELECT COUNT(*) AS n FROM samples").fetchone()["n"]
    return {
        "total": int(total),
        "by_label": {row["label"]: int(row["amount"]) for row in grouped},
        "players_by_label": {row["label"]: int(row["amount"]) for row in players},
        "recent": [
            {**dict(row), "created_at": row["created_at"].isoformat()}
            for row in recent
        ],
        "model_info": MODEL_INFO,
        "model_id": MODEL_ID,
        "feature_count": FEATURE_COUNT,
    }


@app.get("/admin/export")
def export_dataset(x_oculusai_key: str | None = Header(default=None)):
    check_key(x_oculusai_key, dataset=True)
    with connect() as con:
        rows = con.execute(
            """
            SELECT label, player, player_uuid AS uuid, source, person, feature_version,
                   features, feature_names, capture_id, row_index, created_at
            FROM samples ORDER BY id
            """
        ).fetchall()
    return {
        "count": len(rows),
        "samples": [
            {**dict(row), "created_at": row["created_at"].isoformat()}
            for row in rows
        ],
    }


@app.get("/sessions")
def sessions(x_oculusai_key: str | None = Header(default=None)):
    check_key(x_oculusai_key)
    with connect() as con:
        rows = con.execute("SELECT * FROM sessions ORDER BY created_at DESC").fetchall()
    return {"sessions": [dict(row) for row in rows]}


@app.post("/sessions/toggle")
async def toggle_session(request: Request, x_oculusai_key: str | None = Header(default=None)):
    check_key(x_oculusai_key)
    body = await request.json()
    with connect() as con:
        row = con.execute("SELECT enabled FROM sessions WHERE id=%s", (str(body.get("id", "")),)).fetchone()
        if row is None:
            raise HTTPException(404, detail="session not found")
        enabled = not row["enabled"]
        con.execute("UPDATE sessions SET enabled=%s WHERE id=%s", (enabled, str(body.get("id", ""))))
    return {"ok": True, "id": body.get("id"), "enabled": enabled}


@app.post("/sessions/remove")
async def remove_session(request: Request, x_oculusai_key: str | None = Header(default=None)):
    check_key(x_oculusai_key)
    body = await request.json()
    with connect() as con:
        result = con.execute("DELETE FROM sessions WHERE id=%s", (str(body.get("id", "")),))
    return {"ok": True, "removed": result.rowcount}


@app.post("/replays")
async def replays(request: Request, x_oculusai_key: str | None = Header(default=None)):
    check_key(x_oculusai_key)
    body = await request.json()
    with connect() as con:
        con.execute("INSERT INTO events(kind,payload) VALUES('replay',%s)", (Jsonb(body),))
    return {"ok": True}


@app.post("/events/{kind}")
async def event(kind: str, request: Request, x_oculusai_key: str | None = Header(default=None)):
    check_key(x_oculusai_key)
    if kind not in {"kick", "alert", "report"}:
        raise HTTPException(404, detail="unknown event")
    body = await request.json()
    with connect() as con:
        con.execute("INSERT INTO events(kind,payload) VALUES(%s,%s)", (kind, Jsonb(body)))
    return {"ok": True}


@app.post("/link/start")
async def link_start(request: Request):
    body = await request.json()
    token = uuid.uuid4().hex[:8].upper()
    return {
        "token": token,
        "url": (PUBLIC_API_URL or "").rstrip("/") + "/dashboard",
        "server": body.get("server", "TexWorld"),
        "expires_in": 600,
    }


@app.get("/link/status/{token}")
def link_status(token: str):
    return {"linked": False, "status": "pending", "token": token}


@app.get("/plugin/latest")
def latest(flavour: str = "paper", x_oculusai_key: str | None = Header(default=None)):
    check_key(x_oculusai_key)
    return {"available": False, "flavour": flavour}


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard():
    page = os.path.join(os.path.dirname(__file__), "dashboard.html")
    try:
        with open(page, "r", encoding="utf-8") as file:
            return HTMLResponse(file.read())
    except OSError:
        raise HTTPException(404, detail="dashboard.html is missing")


