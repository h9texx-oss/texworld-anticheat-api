import json
import os
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, HTMLResponse
from pydantic import BaseModel
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
import joblib

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv("DATA_DIR", str(APP_DIR / "data")))
DATA_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = DATA_DIR / "oculusai.db"
MODEL_PATH = DATA_DIR / "model.joblib"
API_KEY = os.getenv("OCULUSAI_API_KEY", "")
DATASET_KEY = os.getenv("OCULUSAI_DATASET_KEY", API_KEY)
MODEL_LOCK = threading.RLock()
MODEL: Any = None
MODEL_ID = "texworld-untrained"
MODEL_INFO = {"trained": False, "samples": 0, "accuracy": None, "trained_at": None}
FEATURE_VERSIONS = [1, 2, 3, 4, 5, 6]

app = FastAPI(title="TexWorld Anticheat API", version="0.1.0",
              description="OculusAI-compatible inference and dataset API for TexWorld.")

def db():
    con = sqlite3.connect(DB_PATH, timeout=30)
    con.row_factory = sqlite3.Row
    return con

def init_db():
    with db() as con:
        con.execute("""CREATE TABLE IF NOT EXISTS samples (
            id INTEGER PRIMARY KEY AUTOINCREMENT, label TEXT NOT NULL,
            player TEXT, uuid TEXT, source TEXT, feature_version INTEGER,
            features TEXT NOT NULL, created_at TEXT NOT NULL)""")
        con.execute("""CREATE TABLE IF NOT EXISTS sessions (
            id TEXT PRIMARY KEY, label TEXT, enabled INTEGER DEFAULT 1,
            created_at TEXT NOT NULL)""")
        con.execute("""CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT, payload TEXT,
            created_at TEXT NOT NULL)""")
        con.commit()

@app.on_event("startup")
def startup():
    init_db()
    load_model()

def load_model():
    global MODEL, MODEL_ID, MODEL_INFO
    if MODEL_PATH.exists():
        try:
            bundle = joblib.load(MODEL_PATH)
            MODEL = bundle["model"]
            MODEL_ID = bundle.get("model_id", "texworld-model")
            MODEL_INFO = bundle.get("info", MODEL_INFO)
        except Exception:
            MODEL = None

def check_key(x_oculusai_key: str | None, dataset: bool = False):
    expected = DATASET_KEY if dataset else API_KEY
    if expected and x_oculusai_key != expected:
        raise HTTPException(status_code=403, detail="Invalid API key")

# OculusAI v6 column schema, in the exact order used by FeatureSchemas.names(6).
_AIM_COLUMNS = [
    "scale_vs_baseline", "yaw_std_rel", "pitch_mean_rel", "pitch_std_rel",
    "yaw_accel_rel", "pitch_accel_rel", "pitch_span_rel", "smoothness",
    "snap_ratio", "zero_ratio", "axis_correlation", "quanta_per_tick",
    "quantum_error", "aim_error_mean", "aim_error_std", "aim_error_min",
]
_HIT_COLUMNS = [
    "crit_rate", "crit_share", "crit_streak_share", "crit_fall_mean",
    "crit_fall_min", "crit_air_ticks_mean", "crit_air_ticks_std",
    "crit_air_ticks_mode_share", "crit_fall_quantum_error",
    "crit_impossible_ratio", "crit_aim_error_delta", "hit_interval_mean",
    "hit_interval_std", "sprint_release_share",
]
OCULUSAI_V6_FEATURE_NAMES = (
    _AIM_COLUMNS + _HIT_COLUMNS
    + [name + "_run_mean" for name in _AIM_COLUMNS]
    + [name + "_run_std" for name in _AIM_COLUMNS]
)

def flatten_features(features: Any, expected: int | None = None) -> list[float]:
    if isinstance(features, dict):
        # The live plugin may send extra named fields. For a v6 model, select
        # the exact 62 columns used during training instead of relying on dict order.
        if expected == len(OCULUSAI_V6_FEATURE_NAMES):
            missing = [name for name in OCULUSAI_V6_FEATURE_NAMES if name not in features]
            if missing:
                raise HTTPException(status_code=422,
                    detail=f"missing {len(missing)} required v6 features: {', '.join(missing[:8])}")
            vals = [features[name] for name in OCULUSAI_V6_FEATURE_NAMES]
        else:
            vals = list(features.values())
    elif isinstance(features, list):
        vals = features
    else:
        raise HTTPException(status_code=422, detail="features must be an object or array")
    try:
        out = [float(v) for v in vals]
    except (TypeError, ValueError):
        raise HTTPException(status_code=422, detail="features must contain numbers")
    if not out or len(out) > 4096 or not np.all(np.isfinite(out)):
        raise HTTPException(status_code=422, detail="invalid feature vector")
    return out

def predict_one(features: Any) -> float:
    global MODEL
    with MODEL_LOCK:
        if MODEL is None:
            return 0.0
        expected = int(getattr(MODEL, "n_features_in_", 0))
        vector = flatten_features(features, expected)
        if len(vector) != expected:
            # Keep feature order/length strict; silently padding can corrupt inference.
            raise HTTPException(status_code=422, detail=f"model expects {expected} features, received {len(vector)}")
        probs = MODEL.predict_proba([vector])[0]
        classes = [str(x).lower() for x in MODEL.classes_]
        cheat_indexes = [i for i, c in enumerate(classes) if c in {"cheat", "cheater", "1", "true", "hacker", "sus"}]
        if cheat_indexes:
            return float(sum(probs[i] for i in cheat_indexes))
        # Dataset convention: label 'legit' is class 0, other class is suspicious.
        legit_indexes = [i for i, c in enumerate(classes) if c in {"legit", "legitimate", "clean", "0", "false", "normal"}]
        if legit_indexes:
            return float(1.0 - sum(probs[i] for i in legit_indexes))
        return float(max(probs))

@app.get("/")
def root():
    return {"name": "TexWorld Anticheat API", "status": "ok", "docs": "/docs"}

@app.get("/health")
def health():
    return {"ok": True, "service": "texworld-anticheat", "model_loaded": MODEL is not None}

@app.get("/status")
def status():
    with db() as con:
        count = con.execute("SELECT COUNT(*) FROM samples").fetchone()[0]
    return {"ok": True, "model_id": MODEL_ID, "model_tier": "custom",
            "model_loaded": MODEL is not None, "samples": count,
            "trained": bool(MODEL_INFO.get("trained"))}

@app.post("/predict")
async def predict(request: Request, x_oculusai_key: str | None = Header(default=None)):
    check_key(x_oculusai_key)
    body = await request.json()
    features = body.get("features")
    if features is None:
        raise HTTPException(422, detail="missing features")
    probability = predict_one(features)
    return {"probability": probability, "model_id": MODEL_ID}

@app.post("/predict/crystal")
async def predict_crystal(request: Request, x_oculusai_key: str | None = Header(default=None)):
    return await predict(request, x_oculusai_key)

@app.get("/plugin/dataset-access")
def dataset_access(x_oculusai_key: str | None = Header(default=None)):
    check_key(x_oculusai_key, dataset=True)
    return {"allowed": True}

@app.get("/plugin/settings")
def plugin_settings(players: int = 0, analysing: int = 0,
                    x_oculusai_key: str | None = Header(default=None)):
    check_key(x_oculusai_key)
    return {
        "allowed_models": [{"id": MODEL_ID, "command": "custom", "name": "TexWorld Custom", "allowed": True}],
        "active_model_id": MODEL_ID, "active_model_choice": "custom",
        "active_model_name": "TexWorld Custom" if MODEL is not None else "Untrained",
        "model_tier": "custom", "plan": "self-hosted",
        "feature_versions": FEATURE_VERSIONS, "predict_wants_ticks": False,
        "crystal_model": False, "model_demoted": False,
        "online_players": players, "analysed_players": analysing,
        "exclusions": []
    }

@app.post("/plugin/model")
async def change_model(request: Request, x_oculusai_key: str | None = Header(default=None)):
    check_key(x_oculusai_key)
    return {"model_id": MODEL_ID, "model_choice": "custom", "model_name": "TexWorld Custom",
            "model_tier": "custom", "predict_wants_ticks": False}

@app.post("/samples")
async def add_samples(request: Request, x_oculusai_key: str | None = Header(default=None)):
    check_key(x_oculusai_key, dataset=True)
    body = await request.json()
    label = str(body.get("label", "")).strip().lower()
    if not label:
        raise HTTPException(422, detail="label is required")
    rows = body.get("samples")
    if not isinstance(rows, list) or not rows:
        raise HTTPException(422, detail="samples must be a non-empty array")
    feature_names = body.get("feature_names") or []
    saved = 0
    now = datetime.now(timezone.utc).isoformat()
    with db() as con:
        for row in rows:
            if not isinstance(row, list) or not row:
                continue
            try:
                vector = [float(v) for v in row]
            except (TypeError, ValueError):
                continue
            if len(vector) > 4096 or not np.all(np.isfinite(vector)):
                continue
            con.execute("""INSERT INTO samples(label,player,uuid,source,feature_version,features,created_at)
                VALUES(?,?,?,?,?,?,?)""",
                (label, body.get("player"), body.get("uuid"), body.get("source"),
                 int(body.get("feature_version") or 0), json.dumps(vector), now))
            saved += 1
        con.commit()
    return {"ok": True, "added": saved, "feature_names": len(feature_names)}

@app.post("/samples/remove")
async def remove_samples(request: Request, x_oculusai_key: str | None = Header(default=None)):
    check_key(x_oculusai_key, dataset=True)
    body = await request.json()
    with db() as con:
        cur = con.execute("DELETE FROM samples WHERE label=? AND uuid=?",
                          (str(body.get("label", "")), str(body.get("uuid", ""))))
        con.commit()
    return {"ok": True, "removed": cur.rowcount}

@app.get("/sessions")
def sessions(x_oculusai_key: str | None = Header(default=None)):
    check_key(x_oculusai_key)
    with db() as con:
        rows = con.execute("SELECT * FROM sessions ORDER BY created_at DESC").fetchall()
    return {"sessions": [dict(r) for r in rows]}

@app.post("/sessions/toggle")
async def toggle_session(request: Request, x_oculusai_key: str | None = Header(default=None)):
    check_key(x_oculusai_key)
    body = await request.json()
    sid = str(body.get("id", ""))
    with db() as con:
        row = con.execute("SELECT enabled FROM sessions WHERE id=?", (sid,)).fetchone()
        if row is None:
            raise HTTPException(404, detail="session not found")
        enabled = 0 if row["enabled"] else 1
        con.execute("UPDATE sessions SET enabled=? WHERE id=?", (enabled, sid))
        con.commit()
    return {"ok": True, "id": sid, "enabled": bool(enabled)}

@app.post("/sessions/remove")
async def remove_session(request: Request, x_oculusai_key: str | None = Header(default=None)):
    check_key(x_oculusai_key)
    body = await request.json()
    with db() as con:
        cur = con.execute("DELETE FROM sessions WHERE id=?", (str(body.get("id", "")),))
        con.commit()
    return {"ok": True, "removed": cur.rowcount}

@app.post("/train")
def train(x_oculusai_key: str | None = Header(default=None)):
    global MODEL, MODEL_ID, MODEL_INFO
    check_key(x_oculusai_key, dataset=True)
    with db() as con:
        rows = con.execute("SELECT label,features FROM samples").fetchall()
    if len(rows) < 20:
        raise HTTPException(400, detail=f"Need at least 20 samples; currently {len(rows)}")
    labels = sorted({str(r["label"]).lower() for r in rows})
    if len(labels) < 2:
        raise HTTPException(400, detail="Need at least two classes, e.g. legit and cheat")
    vectors, y = [], []
    expected_len = None
    for row in rows:
        vec = json.loads(row["features"])
        if expected_len is None:
            expected_len = len(vec)
        if len(vec) == expected_len:
            vectors.append(vec); y.append(str(row["label"]).lower())
    if len(set(y)) < 2 or len(y) < 20:
        raise HTTPException(400, detail="Not enough consistent feature vectors from two classes")
    X = np.asarray(vectors, dtype=np.float32)
    y_arr = np.asarray(y)
    stratify = y_arr if min(np.bincount(np.unique(y_arr, return_inverse=True)[1])) >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_arr, test_size=0.2, random_state=42, stratify=stratify)
    model = RandomForestClassifier(n_estimators=250, max_depth=None,
                                   min_samples_leaf=2, class_weight="balanced",
                                   random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    accuracy = float(accuracy_score(y_test, model.predict(X_test)))
    model_id = "texworld-" + uuid.uuid4().hex[:10]
    info = {"trained": True, "samples": len(y), "accuracy": accuracy,
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "features": expected_len, "classes": labels}
    with MODEL_LOCK:
        joblib.dump({"model": model, "model_id": model_id, "info": info}, MODEL_PATH)
        MODEL, MODEL_ID, MODEL_INFO = model, model_id, info
    return {"ok": True, "model_id": MODEL_ID, **MODEL_INFO}

@app.get("/plugin/latest")
def latest(flavour: str = "paper", x_oculusai_key: str | None = Header(default=None)):
    check_key(x_oculusai_key)
    return {"available": False, "flavour": flavour}

@app.post("/replays")
async def replays(request: Request, x_oculusai_key: str | None = Header(default=None)):
    check_key(x_oculusai_key)
    body = await request.json()
    with db() as con:
        con.execute("INSERT INTO events(kind,payload,created_at) VALUES(?,?,?)",
                    ("replay", json.dumps(body), datetime.now(timezone.utc).isoformat()))
        con.commit()
    return {"ok": True}

@app.post("/events/{kind}")
async def event(kind: str, request: Request, x_oculusai_key: str | None = Header(default=None)):
    check_key(x_oculusai_key)
    if kind not in {"kick", "alert", "report"}:
        raise HTTPException(404, detail="unknown event")
    body = await request.json()
    with db() as con:
        con.execute("INSERT INTO events(kind,payload,created_at) VALUES(?,?,?)",
                    (kind, json.dumps(body), datetime.now(timezone.utc).isoformat()))
        con.commit()
    return {"ok": True}

@app.post("/link/start")
async def link_start(request: Request):
    body = await request.json()
    token = uuid.uuid4().hex[:8].upper()
    return {"token": token, "url": "https://github.com/h9texx-oss/texworld-anticheat-api",
            "server": body.get("server", "TexWorld"), "expires_in": 600}

@app.get("/link/status/{token}")
def link_status(token: str):
    return {"linked": False, "status": "pending", "token": token}

@app.get("/admin/export")
def export_dataset(x_oculusai_key: str | None = Header(default=None)):
    check_key(x_oculusai_key, dataset=True)
    with db() as con:
        rows = con.execute("SELECT label,player,uuid,source,feature_version,features,created_at FROM samples").fetchall()
    return {"samples": [dict(r) for r in rows], "count": len(rows)}

@app.exception_handler(Exception)
async def unexpected_error(request: Request, exc: Exception):
    return JSONResponse(status_code=500, content={"detail": "internal server error"})

@app.get("/admin/summary")
def admin_summary(x_oculusai_key: str | None = Header(default=None)):
    check_key(x_oculusai_key, dataset=True)
    with db() as con:
        grouped = con.execute("SELECT label, COUNT(*) AS amount FROM samples GROUP BY label ORDER BY label").fetchall()
        recent = con.execute("""SELECT label, player, source, feature_version, created_at
            FROM samples ORDER BY id DESC LIMIT 50""").fetchall()
    return {
        "by_label": {str(r["label"]): int(r["amount"]) for r in grouped},
        "recent": [dict(r) for r in recent],
        "model_info": MODEL_INFO
    }

@app.get("/dashboard", response_class=HTMLResponse)
def dashboard():
    page = Path(__file__).with_name("dashboard.html")
    if not page.exists():
        raise HTTPException(status_code=404, detail="dashboard.html is missing")
    return HTMLResponse(page.read_text(encoding="utf-8"))
