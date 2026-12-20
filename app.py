"""
SpamShield AI - SMS Spam Detection (Flask)

Uses the user's trained Keras SimpleRNN (rnnmodel.pkl) together with the Keras
Tokenizer used during training (tokenizer.pkl).

To keep the deployment light enough for Render's free tier, TensorFlow is NOT
needed: both pickles are read with a restricted unpickler, the weights are
taken straight from the saved Keras archive, and the forward pass
(Embedding -> SimpleRNN(tanh) -> Dense(sigmoid)) is executed with NumPy. The
output matches Keras to ~1e-6.

Preprocessing (identical to training):
  lowercase -> strip Keras default punctuation filters -> split on spaces ->
  word index (top 5000 words, unknown words dropped) -> keep last 50 ids ->
  pre-pad with zeros to length 50.
"""

import csv
import io
import json
import os
import pickle
import re
import secrets
import sqlite3
import tempfile
import zipfile
import collections
import builtins
from contextlib import closing
from datetime import datetime, timezone

import h5py
import numpy as np
from flask import Flask, Response, jsonify, request, g
from werkzeug.middleware.proxy_fix import ProxyFix

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.environ.get("MODEL_PATH", os.path.join(BASE_DIR, "rnnmodel.pkl"))
TOKENIZER_PATH = os.environ.get("TOKENIZER_PATH", os.path.join(BASE_DIR, "tokenizer.pkl"))
DB_PATH = os.environ.get("DB_PATH", os.path.join(BASE_DIR, "spamshield.db"))

MAX_LEN = 50                 # sequence length the model was trained with
MAX_MESSAGE_CHARS = 1000     # input limit
MAX_HISTORY_PER_SESSION = 500
HISTORY_RETENTION_DAYS = 30
COOKIE_NAME = "ss_sid"
SID_RE = re.compile(r"^[0-9a-f]{32}$")

# --------------------------------------------------------------------------
# Real evaluation results for this model + tokenizer.
# Computed by running the model over the public SMS Spam Collection
# (5,171 unique messages, threshold 0.5). These messages overlap with the data
# the model was trained on, so this is NOT a held-out test score. If you have
# the test-set numbers from your notebook, edit this dictionary.
# --------------------------------------------------------------------------
MODEL_EVAL = {
    "dataset": "Public SMS Spam Collection (unique messages)",
    "messages": 5171,
    "spam": 653,
    "ham": 4518,
    "accuracy": 99.28,
    "precision": 99.04,
    "recall": 95.25,
    "f1": 97.11,
    "confusion": {
        "tp": 622,
        "fp": 6,
        "fn": 31,
        "tn": 4512
    }
}

app = Flask(__name__)
app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024


# --------------------------------------------------------------------------
# Safe loading of the two pickles (no TensorFlow / Keras import needed)
# --------------------------------------------------------------------------
class _KerasSequentialStub:
    """Stands in for keras Sequential so the pickle hands back the raw .keras archive."""

    @staticmethod
    def _unpickle_model(buf):
        return buf


class _ModelUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "builtins" and name == "getattr":
            return getattr
        if module == "keras.src.models.sequential" and name == "Sequential":
            return _KerasSequentialStub
        if module == "_io" and name == "BytesIO":
            return io.BytesIO
        raise pickle.UnpicklingError(f"Unexpected object in model file: {module}.{name}")


class _TokenizerState:
    """Placeholder for keras Tokenizer; only its attributes are used."""


class _TokenizerUnpickler(pickle.Unpickler):
    SAFE_BUILTINS = {"int", "float", "str", "list", "dict", "set", "tuple", "bool"}

    def find_class(self, module, name):
        if name == "Tokenizer" and "preprocessing" in module:
            return _TokenizerState
        if module == "collections" and name in ("OrderedDict", "defaultdict"):
            return getattr(collections, name)
        if module == "builtins" and name in self.SAFE_BUILTINS:
            return getattr(builtins, name)
        raise pickle.UnpicklingError(f"Unexpected object in tokenizer file: {module}.{name}")


class RNNClassifier:
    """Embedding -> SimpleRNN(tanh, last state) -> Dense(sigmoid), in NumPy."""

    def __init__(self, emb, kernel, recurrent, bias, dense_w, dense_b, info):
        self.emb = emb.astype(np.float32)
        self.kernel = kernel.astype(np.float32)
        self.recurrent = recurrent.astype(np.float32)
        self.bias = bias.astype(np.float32)
        self.dense_w = dense_w.astype(np.float32)
        self.dense_b = dense_b.astype(np.float32)
        self.info = info

    def predict(self, ids, logits=False):
        ids = np.asarray(ids, dtype=np.int64)
        if ids.ndim == 1:
            ids = ids[None, :]
        if ids.min() < 0 or ids.max() >= self.emb.shape[0]:
            raise ValueError("Token id outside the model vocabulary.")
        x = self.emb[ids] @ self.kernel + self.bias
        h = np.zeros((ids.shape[0], self.recurrent.shape[0]), dtype=np.float32)
        for t in range(ids.shape[1]):
            h = np.tanh(x[:, t, :] + h @ self.recurrent)
        z = (h @ self.dense_w + self.dense_b).ravel()
        if logits:
            return z
        return 1.0 / (1.0 + np.exp(-z))


def load_model(path):
    with open(path, "rb") as fh:
        archive = _ModelUnpickler(fh).load()
    if not isinstance(archive, io.BytesIO):
        raise ValueError("Unrecognised model file format.")
    with zipfile.ZipFile(archive) as z:
        config = json.loads(z.read("config.json"))
        weights = z.read("model.weights.h5")
    layers = [l for l in config["config"]["layers"] if l["class_name"] != "InputLayer"]
    kinds = [l["class_name"] for l in layers]
    if kinds != ["Embedding", "SimpleRNN", "Dense"]:
        raise ValueError(f"Unsupported architecture: {kinds}")
    emb_l, rnn_l, dense_l = layers
    if rnn_l["config"].get("activation") != "tanh" or rnn_l["config"].get("return_sequences"):
        raise ValueError("Unsupported SimpleRNN configuration.")
    if dense_l["config"].get("activation") != "sigmoid" or dense_l["config"].get("units") != 1:
        raise ValueError("Unsupported output layer (expected 1 sigmoid unit).")
    if emb_l["config"].get("mask_zero"):
        raise ValueError("Embedding mask_zero is not supported.")
    with h5py.File(io.BytesIO(weights), "r") as f:
        en, rn, dn = emb_l["config"]["name"], rnn_l["config"]["name"], dense_l["config"]["name"]
        emb = f[f"layers/{en}/vars/0"][()]
        kernel = f[f"layers/{rn}/cell/vars/0"][()]
        recurrent = f[f"layers/{rn}/cell/vars/1"][()]
        bias = f[f"layers/{rn}/cell/vars/2"][()]
        dense_w = f[f"layers/{dn}/vars/0"][()]
        dense_b = f[f"layers/{dn}/vars/1"][()]
    info = {
        "vocab_size": int(emb.shape[0]),
        "embedding_dim": int(emb.shape[1]),
        "rnn_units": int(recurrent.shape[0]),
        "parameters": int(emb.size + kernel.size + recurrent.size + bias.size + dense_w.size + dense_b.size),
    }
    return RNNClassifier(emb, kernel, recurrent, bias, dense_w, dense_b, info)


class KerasTokenizerLite:
    """Re-implements Keras Tokenizer.texts_to_sequences for a fitted tokenizer."""

    def __init__(self, state):
        self.word_index = dict(state["word_index"])
        self.num_words = state.get("num_words")
        self.filters = state.get("filters", "")
        self.lower = state.get("lower", True)
        self.split = state.get("split", " ")
        self.oov_token = state.get("oov_token")
        self.document_count = state.get("document_count")
        self.vocab_total = len(self.word_index)
        self._table = str.maketrans({c: self.split for c in self.filters})
        self._oov_index = self.word_index.get(self.oov_token) if self.oov_token else None

    def words(self, text):
        if self.lower:
            text = text.lower()
        return [w for w in text.translate(self._table).split(self.split) if w]

    def encode(self, text):
        """Return (all_words, [(word, id), ...]) exactly like texts_to_sequences."""
        words = self.words(text)
        pairs = []
        for w in words:
            i = self.word_index.get(w)
            if i is not None:
                if self.num_words and i >= self.num_words:
                    if self._oov_index is not None:
                        pairs.append((w, self._oov_index))
                else:
                    pairs.append((w, i))
            elif self.oov_token is not None and self._oov_index is not None:
                pairs.append((w, self._oov_index))
        return words, pairs


MODEL = None
TOKENIZER = None
LOAD_ERROR = None


def load_assets():
    global MODEL, TOKENIZER, LOAD_ERROR
    problems = []
    if not os.path.isfile(MODEL_PATH):
        problems.append("Model file 'rnnmodel.pkl' was not found next to app.py.")
    if not os.path.isfile(TOKENIZER_PATH):
        problems.append("Tokenizer file 'tokenizer.pkl' was not found next to app.py.")
    if problems:
        LOAD_ERROR = " ".join(problems)
        return
    try:
        MODEL = load_model(MODEL_PATH)
        with open(TOKENIZER_PATH, "rb") as fh:
            state = _TokenizerUnpickler(fh).load().__dict__
        TOKENIZER = KerasTokenizerLite(state)
        if TOKENIZER.num_words and TOKENIZER.num_words > MODEL.info["vocab_size"]:
            raise ValueError("Tokenizer vocabulary is larger than the model's embedding table.")
        LOAD_ERROR = None
    except Exception as exc:  # noqa: BLE001
        MODEL = TOKENIZER = None
        LOAD_ERROR = f"Could not load model files: {exc}"


load_assets()


# --------------------------------------------------------------------------
# Prediction logic
# --------------------------------------------------------------------------
def pad_pre(ids):
    ids = ids[-MAX_LEN:]
    row = np.zeros(MAX_LEN, dtype=np.int64)
    if ids:
        row[-len(ids):] = ids
    return row


def confidence_level(conf):
    if conf >= 0.90:
        return "High"
    if conf >= 0.75:
        return "Medium"
    return "Low"


def analyze(text):
    words, pairs = TOKENIZER.encode(text)
    if not pairs:
        raise ValueError(
            "This message has no words the model recognises, so it cannot be classified. "
            "Please paste a real SMS written in English."
        )
    used = pairs[-MAX_LEN:]
    truncated = len(pairs) > MAX_LEN
    base = float(MODEL.predict(pad_pre([i for _, i in used]))[0])
    label = "SPAM" if base >= 0.5 else "HAM"

    # Which words mattered? Remove each distinct word and measure how far the
    # model's raw score (logit) moves. Logits are used because the probability
    # saturates near 0/1 for clear-cut messages.
    uniq = []
    for w, _ in used:
        if w not in uniq:
            uniq.append(w)
    z_base = float(MODEL.predict(pad_pre([i for _, i in used]), logits=True)[0])
    variants = np.stack([pad_pre([i for ww, i in used if ww != w]) for w in uniq])
    z_without = MODEL.predict(variants, logits=True)
    sign = 1.0 if label == "SPAM" else -1.0
    scored = [(w, sign * (z_base - float(z))) for w, z in zip(uniq, z_without)]
    scored = [(w, d) for w, d in scored if d > 0.25]
    total_push = sum(d for _, d in scored)
    keywords = [{"word": w, "impact": round(d / total_push * 100)} for w, d in
                sorted(scored, key=lambda x: x[1], reverse=True)[:5]] if total_push > 0 else []

    conf = base if label == "SPAM" else 1.0 - base
    return {
        "label": label,
        "confidence": round(conf * 100, 4),
        "spam_probability": round(base * 100, 4),
        "keywords": keywords[:5],
        "words_total": len(words),
        "words_known": len(pairs),
        "truncated": truncated,
    }


def fmt_pct(n):
    return ">99.9%" if 99.95 <= n < 100 else ("<0.1%" if 0 < n <= 0.05 else f"{n:.1f}%")


def explain(row):
    conf = row["confidence"]
    level = confidence_level(conf / 100.0)
    if row["label"] == "SPAM":
        text = (f"The model rates this message as spam with {fmt_pct(conf)} confidence "
                f"(spam probability {fmt_pct(row['spam_probability'])}).")
    else:
        text = (f"The model rates this message as legitimate (ham) with {fmt_pct(conf)} confidence "
                f"(spam probability {fmt_pct(row['spam_probability'])}).")
    kws = row["keywords"]
    if kws:
        toward = "spam" if row["label"] == "SPAM" else "ham"
        text += " Words that pushed the result toward " + toward + ": " + ", ".join(k["word"] for k in kws[:3]) + "."
    if level == "Low":
        text += " Confidence is low, so treat this result with caution."
    return text


# --------------------------------------------------------------------------
# Database (SQLite) - history is private to each browser session
# --------------------------------------------------------------------------
def _resolve_db_path():
    path = DB_PATH
    try:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with closing(sqlite3.connect(path)) as c:
            c.execute("CREATE TABLE IF NOT EXISTS _probe (x INTEGER)")
            c.commit()
        return path
    except Exception:  # noqa: BLE001
        return os.path.join(tempfile.gettempdir(), "spamshield.db")


DB_FILE = _resolve_db_path()


def db():
    if "db" not in g:
        g.db = sqlite3.connect(DB_FILE, timeout=15)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(_exc):
    conn = g.pop("db", None)
    if conn is not None:
        conn.close()


def init_db():
    with closing(sqlite3.connect(DB_FILE, timeout=15)) as c:
        try:
            c.execute("PRAGMA journal_mode=WAL")
        except sqlite3.DatabaseError:
            pass
        c.execute(
            """CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sid TEXT NOT NULL,
                message TEXT NOT NULL,
                label TEXT NOT NULL,
                confidence REAL NOT NULL,
                spam_probability REAL NOT NULL,
                keywords TEXT NOT NULL DEFAULT '[]',
                words_total INTEGER NOT NULL DEFAULT 0,
                words_known INTEGER NOT NULL DEFAULT 0,
                truncated INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            )"""
        )
        c.execute("CREATE INDEX IF NOT EXISTS idx_pred_sid_time ON predictions (sid, created_at)")
        c.execute("DELETE FROM predictions WHERE created_at < datetime('now', ?)",
                  (f"-{HISTORY_RETENTION_DAYS} days",))
        c.commit()


init_db()


def now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def row_to_dict(r):
    d = {
        "id": r["id"],
        "message": r["message"],
        "label": r["label"],
        "confidence": r["confidence"],
        "spam_probability": r["spam_probability"],
        "level": confidence_level(r["confidence"] / 100.0),
        "keywords": json.loads(r["keywords"] or "[]"),
        "words_total": r["words_total"],
        "words_known": r["words_known"],
        "truncated": bool(r["truncated"]),
        "created_at": r["created_at"],
    }
    d["explanation"] = explain(d)
    return d


# --------------------------------------------------------------------------
# Session cookie (random id; scopes history to this browser)
# --------------------------------------------------------------------------
@app.before_request
def ensure_session():
    sid = request.cookies.get(COOKIE_NAME, "")
    g.new_sid = False
    if not SID_RE.match(sid):
        sid = secrets.token_hex(16)
        g.new_sid = True
    g.sid = sid


@app.after_request
def set_headers(resp):
    if getattr(g, "new_sid", False):
        resp.set_cookie(COOKIE_NAME, g.sid, max_age=60 * 60 * 24 * HISTORY_RETENTION_DAYS,
                        httponly=True, samesite="Lax", secure=request.is_secure)
    resp.headers.setdefault("X-Content-Type-Options", "nosniff")
    resp.headers.setdefault("Referrer-Policy", "same-origin")
    if request.path.startswith("/api/"):
        resp.headers["Cache-Control"] = "no-store"
    return resp


def err(message, status=400):
    return jsonify(error=message), status


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------
@app.route("/")
def index():
    return Response(PAGE, mimetype="text/html")


@app.route("/health")
def health():
    ok = MODEL is not None and TOKENIZER is not None
    return jsonify(ok=ok, error=LOAD_ERROR), (200 if ok else 503)


@app.route("/api/model")
def api_model():
    info = MODEL.info if MODEL else {}
    tok = {}
    if TOKENIZER:
        tok = {
            "vocabulary_in_tokenizer": TOKENIZER.vocab_total,
            "vocabulary_used": TOKENIZER.num_words,
            "fitted_on_messages": TOKENIZER.document_count,
        }
    return jsonify(ok=MODEL is not None, error=LOAD_ERROR, model=info, tokenizer=tok,
                   max_len=MAX_LEN, evaluation=MODEL_EVAL)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    if MODEL is None or TOKENIZER is None:
        return err(LOAD_ERROR or "The model is not available.", 503)
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or not isinstance(data.get("message"), str):
        return err("Please send the SMS text to analyse.")
    message = data["message"].replace("\x00", "").strip()
    if not message:
        return err("Please paste an SMS message first.")
    if len(message) > MAX_MESSAGE_CHARS:
        return err(f"Message is too long. Limit is {MAX_MESSAGE_CHARS} characters.")
    try:
        res = analyze(message)
    except ValueError as exc:
        return err(str(exc), 422)
    except Exception:  # noqa: BLE001
        app.logger.exception("prediction failed")
        return err("Prediction failed unexpectedly. Please try again.", 500)

    conn = db()
    created = now_iso()
    cur = conn.execute(
        """INSERT INTO predictions (sid, message, label, confidence, spam_probability, keywords,
           words_total, words_known, truncated, created_at) VALUES (?,?,?,?,?,?,?,?,?,?)""",
        (g.sid, message, res["label"], res["confidence"], res["spam_probability"],
         json.dumps(res["keywords"]), res["words_total"], res["words_known"],
         int(res["truncated"]), created),
    )
    conn.execute(
        """DELETE FROM predictions WHERE sid = ? AND id NOT IN
           (SELECT id FROM predictions WHERE sid = ? ORDER BY id DESC LIMIT ?)""",
        (g.sid, g.sid, MAX_HISTORY_PER_SESSION),
    )
    conn.commit()
    row = conn.execute("SELECT * FROM predictions WHERE id = ?", (cur.lastrowid,)).fetchone()
    return jsonify(row_to_dict(row))


def _like_escape(s):
    return s.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


@app.route("/api/history")
def api_history():
    q = (request.args.get("q") or "").strip()[:200]
    label = (request.args.get("label") or "all").upper()
    sort = "ASC" if request.args.get("sort") == "oldest" else "DESC"
    try:
        page = max(1, int(request.args.get("page", 1)))
        per_page = min(50, max(1, int(request.args.get("per_page", 10))))
    except ValueError:
        return err("Invalid paging values.")
    where, args = ["sid = ?"], [g.sid]
    if q:
        where.append("message LIKE ? ESCAPE '\\'")
        args.append(f"%{_like_escape(q)}%")
    if label in ("SPAM", "HAM"):
        where.append("label = ?")
        args.append(label)
    if request.args.get("from"):
        where.append("created_at >= ?")
        args.append(request.args["from"][:20])
    if request.args.get("to"):
        where.append("created_at <= ?")
        args.append(request.args["to"][:20])
    clause = " AND ".join(where)
    conn = db()
    total = conn.execute(f"SELECT COUNT(*) FROM predictions WHERE {clause}", args).fetchone()[0]
    pages = max(1, -(-total // per_page))
    page = min(page, pages)
    rows = conn.execute(
        f"SELECT * FROM predictions WHERE {clause} ORDER BY created_at {sort}, id {sort} LIMIT ? OFFSET ?",
        args + [per_page, (page - 1) * per_page],
    ).fetchall()
    return jsonify(items=[row_to_dict(r) for r in rows], total=total, page=page, pages=pages, per_page=per_page)


@app.route("/api/history/<int:rec_id>", methods=["DELETE"])
def api_delete_one(rec_id):
    conn = db()
    cur = conn.execute("DELETE FROM predictions WHERE id = ? AND sid = ?", (rec_id, g.sid))
    conn.commit()
    if cur.rowcount == 0:
        return err("That record was not found.", 404)
    return jsonify(deleted=rec_id)


@app.route("/api/history", methods=["DELETE"])
def api_clear():
    conn = db()
    cur = conn.execute("DELETE FROM predictions WHERE sid = ?", (g.sid,))
    conn.commit()
    return jsonify(deleted=cur.rowcount)


@app.route("/api/stats")
def api_stats():
    conn = db()
    rows = conn.execute(
        "SELECT label, confidence, created_at FROM predictions WHERE sid = ? ORDER BY created_at ASC, id ASC",
        (g.sid,),
    ).fetchall()
    spam = sum(1 for r in rows if r["label"] == "SPAM")
    total = len(rows)
    avg = {}
    for lab in ("SPAM", "HAM"):
        vals = [r["confidence"] for r in rows if r["label"] == lab]
        avg[lab.lower()] = round(sum(vals) / len(vals), 2) if vals else None
    return jsonify(
        total=total, spam=spam, ham=total - spam, avg_confidence=avg,
        events=[{"t": r["created_at"], "label": r["label"], "confidence": r["confidence"]} for r in rows],
    )


def _csv_safe(value):
    value = str(value)
    return "'" + value if value[:1] in ("=", "+", "-", "@", "\t", "\r") else value


@app.route("/api/export.csv")
def api_export():
    rows = db().execute(
        "SELECT * FROM predictions WHERE sid = ? ORDER BY created_at DESC, id DESC", (g.sid,)
    ).fetchall()
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["id", "created_at_utc", "prediction", "confidence_percent", "spam_probability_percent", "message"])
    for r in rows:
        w.writerow([r["id"], r["created_at"], r["label"], r["confidence"], r["spam_probability"], _csv_safe(r["message"])])
    return Response(buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=spamshield-history.csv"})


@app.route("/api/logout", methods=["POST"])
def api_logout():
    """Ends this browser session: erases its history and forgets the session id."""
    conn = db()
    conn.execute("DELETE FROM predictions WHERE sid = ?", (g.sid,))
    conn.commit()
    resp = jsonify(ok=True)
    resp.delete_cookie(COOKIE_NAME)
    g.new_sid = False
    return resp


@app.errorhandler(404)
def not_found(_e):
    if request.path.startswith("/api/"):
        return err("Not found.", 404)
    return Response(PAGE, mimetype="text/html")


@app.errorhandler(405)
def bad_method(_e):
    return err("Method not allowed.", 405)


@app.errorhandler(413)
def too_large(_e):
    return err("Request is too large.", 413)


# --------------------------------------------------------------------------
# Frontend (HTML + CSS + JS embedded)
# --------------------------------------------------------------------------
PAGE = r"""<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SpamShield AI | SMS Spam Detection</title>
<meta name="description" content="Detect spam SMS messages with a trained recurrent neural network.">
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'%3E%3Crect width='64' height='64' rx='16' fill='%239AB17A'/%3E%3Cpath d='M32 12l16 6v12c0 11-7 18-16 22-9-4-16-11-16-22V18z' fill='%23fff'/%3E%3Cpath d='M24 31l6 6 11-12' fill='none' stroke='%239AB17A' stroke-width='5' stroke-linecap='round' stroke-linejoin='round'/%3E%3C/svg%3E">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap" rel="stylesheet">
<script>
(function () {
  try {
    var t = localStorage.getItem("spamshield-theme");
    if (t !== "light" && t !== "dark") {
      t = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
    }
    document.documentElement.setAttribute("data-theme", t);
    if (localStorage.getItem("spamshield-motion") === "reduced") document.documentElement.classList.add("reduce-motion");
  } catch (e) {}
})();
</script>
<style>
:root {
  --sage: #9AB17A; --sage-l: #C3CC9B; --cream: #E4DFB5; --beige: #FBE8CE;
  --bg: #FBE8CE; --card: #FFFFFF; --card-2: #FAF6E6;
  --text: #2f3a22; --muted: #7b806d; --line: rgba(47, 58, 34, .11);
  --spam: #B5654D; --spam-bg: #F6E0D7; --ham: #587539; --ham-bg: #E4EDD3;
  --side-bg: linear-gradient(180deg, #A9BE8C 0%, #8FA96E 100%); --side-text: #25301a; --side-soft: rgba(37, 48, 26, .08);
  --head-bg: rgba(255, 255, 255, .8); --shadow: 0 14px 36px rgba(86, 104, 54, .15);
  --btn-text: #1f2916; --input: #fffdf6;
  --blob-a: #C3CC9B; --blob-b: rgba(228, 223, 181, .8); --blob-c: rgba(154, 177, 122, .35);
  --hdr: 68px; --side-w: 250px;
}
[data-theme="dark"] {
  --bg: #12170d; --card: #1e2616; --card-2: #263020;
  --text: #eef0df; --muted: #a9b290; --line: rgba(228, 223, 181, .13);
  --spam: #E3977F; --spam-bg: rgba(181, 101, 77, .24); --ham: #B7D393; --ham-bg: rgba(154, 177, 122, .2);
  --side-bg: linear-gradient(180deg, #36432b 0%, #252e1b 100%); --side-text: #E4DFB5; --side-soft: rgba(228, 223, 181, .09);
  --head-bg: rgba(22, 28, 15, .82); --shadow: 0 14px 36px rgba(0, 0, 0, .45);
  --input: #161d10;
  --blob-a: rgba(154, 177, 122, .22); --blob-b: rgba(228, 223, 181, .07); --blob-c: rgba(195, 204, 155, .1);
}
* { box-sizing: border-box; margin: 0; padding: 0; }
html { scroll-behavior: smooth; }
body {
  font-family: "Inter", system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; color: var(--text); background: var(--bg);
  line-height: 1.55; min-height: 100vh; overflow-x: hidden;
}
body, .head, .side, .card, .btn, .input, .modal, .drop, .badge, .nav a, .stat, table td, table th, .seg button {
  transition: background-color .35s ease, color .35s ease, border-color .35s ease, box-shadow .3s ease, transform .25s ease, opacity .3s ease;
}
h1, h2, h3, .brand b { font-family: "Plus Jakarta Sans", "Inter", sans-serif; }
button { font: inherit; color: inherit; }
svg.ic { width: 20px; height: 20px; flex-shrink: 0; fill: none; stroke: currentColor; stroke-width: 2; stroke-linecap: round; stroke-linejoin: round; }
.blob { position: fixed; border-radius: 50%; pointer-events: none; z-index: 0; }
.blob.a { width: 420px; height: 420px; background: var(--blob-a); top: -140px; right: -100px; }
.blob.b { width: 560px; height: 560px; background: var(--blob-b); bottom: -260px; left: 120px; }
.blob.c { width: 300px; height: 300px; background: var(--blob-c); top: 38%; right: -120px; }

/* Header */
.head { position: fixed; inset: 0 0 auto 0; height: var(--hdr); z-index: 60; display: flex; align-items: center; gap: 16px; padding: 0 22px;
  background: var(--head-bg); backdrop-filter: blur(16px); -webkit-backdrop-filter: blur(16px); border-bottom: 1px solid var(--line); }
.brand { display: flex; align-items: center; gap: 11px; text-decoration: none; color: var(--text); width: calc(var(--side-w) - 22px); flex-shrink: 0; }
.brand .logo { width: 40px; height: 40px; border-radius: 13px; background: linear-gradient(135deg, #9AB17A, #7f9a5c); display: grid; place-items: center; color: #fff; box-shadow: 0 6px 14px rgba(110, 139, 77, .4); }
.brand b { font-size: 1.15rem; font-weight: 800; letter-spacing: -.01em; }
.brand b span { color: var(--ham); }
.menu-btn { display: none; }
.search { flex: 1; max-width: 460px; position: relative; }
.search svg { position: absolute; left: 14px; top: 50%; transform: translateY(-50%); width: 18px; height: 18px; color: var(--muted); }
.search input { width: 100%; height: 42px; border-radius: 999px; border: 1.5px solid var(--line); background: var(--input); color: var(--text); padding: 0 16px 0 42px; font: inherit; font-size: .9rem; outline: none; }
.search input:focus { border-color: var(--sage); box-shadow: 0 0 0 4px rgba(154, 177, 122, .25); }
.head-right { margin-left: auto; display: flex; align-items: center; gap: 10px; }
.icon-btn { width: 42px; height: 42px; border-radius: 50%; border: 1.5px solid var(--line); background: var(--card); color: var(--text); cursor: pointer; display: grid; place-items: center; position: relative; }
.icon-btn:hover { background: var(--cream); transform: translateY(-1px); }
[data-theme="dark"] .icon-btn:hover { background: var(--card-2); }
.dot { position: absolute; top: -3px; right: -3px; min-width: 18px; height: 18px; border-radius: 9px; background: var(--spam); color: #fff; font-size: .66rem; font-weight: 700; display: none; place-items: center; padding: 0 4px; }
.dot.show { display: grid; }
.theme-ic .moon { display: none; }
[data-theme="dark"] .theme-ic .sun { display: none; }
[data-theme="dark"] .theme-ic .moon { display: block; }
.profile { display: flex; align-items: center; gap: 10px; padding: 4px 14px 4px 4px; border-radius: 999px; border: 1.5px solid var(--line); background: var(--card); cursor: pointer; }
.profile:hover { background: var(--cream); }
[data-theme="dark"] .profile:hover { background: var(--card-2); }
.avatar { width: 34px; height: 34px; border-radius: 50%; background: var(--sage); color: #1f2916; display: grid; place-items: center; font-weight: 800; font-size: .85rem; }
.profile span { font-weight: 600; font-size: .86rem; max-width: 110px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.drop { position: absolute; top: 54px; right: 0; width: 340px; background: var(--card); border: 1px solid var(--line); border-radius: 18px; box-shadow: var(--shadow); opacity: 0; transform: translateY(-8px) scale(.98); pointer-events: none; transform-origin: top right; overflow: hidden; }
.drop.open { opacity: 1; transform: none; pointer-events: auto; }
.drop-head { display: flex; justify-content: space-between; align-items: center; padding: 14px 16px; border-bottom: 1px solid var(--line); font-weight: 700; font-size: .92rem; }
.drop-head button { border: none; background: none; color: var(--ham); font-weight: 600; font-size: .78rem; cursor: pointer; }
.notes { max-height: 320px; overflow-y: auto; }
.note { display: flex; gap: 12px; padding: 12px 16px; border-bottom: 1px solid var(--line); font-size: .84rem; }
.note:last-child { border-bottom: none; }
.note.unread { background: var(--card-2); }
.note i { width: 32px; height: 32px; border-radius: 10px; display: grid; place-items: center; flex-shrink: 0; font-style: normal; }
.note i.spam { background: var(--spam-bg); color: var(--spam); } .note i.ok { background: var(--ham-bg); color: var(--ham); } .note i.info { background: var(--cream); color: #5b6340; }
.note small { display: block; color: var(--muted); font-size: .72rem; }
.note-empty { padding: 26px 16px; text-align: center; color: var(--muted); font-size: .85rem; }

/* Sidebar */
.side { position: fixed; top: var(--hdr); left: 0; bottom: 0; width: var(--side-w); z-index: 50; background: var(--side-bg); color: var(--side-text); padding: 22px 16px 18px; display: flex; flex-direction: column; overflow-y: auto; border-radius: 0 30px 0 0; }
.side small.cap { font-size: .68rem; letter-spacing: .12em; font-weight: 700; opacity: .7; padding: 0 12px 10px; text-transform: uppercase; }
.nav { display: grid; gap: 4px; }
.nav a { display: flex; align-items: center; gap: 13px; padding: 12px 14px; border-radius: 14px; color: inherit; text-decoration: none; font-weight: 600; font-size: .9rem; cursor: pointer; }
.nav a:hover { background: var(--side-soft); transform: translateX(3px); }
.nav a.active { background: #fff; color: #2f3a22; box-shadow: 0 8px 18px rgba(47, 58, 34, .16); }
[data-theme="dark"] .nav a.active { background: var(--sage); color: #1f2916; }
.nav .sep { height: 1px; background: var(--side-soft); margin: 10px 6px; }
.nav a.logout:hover { background: rgba(181, 101, 77, .2); }
.side-card { margin-top: auto; background: var(--side-soft); border-radius: 18px; padding: 14px; font-size: .8rem; }
.side-card b { display: flex; align-items: center; gap: 8px; font-size: .84rem; margin-bottom: 4px; }
.pulse { width: 9px; height: 9px; border-radius: 50%; background: #5d8a3a; box-shadow: 0 0 0 0 rgba(93, 138, 58, .6); animation: pulse 2s infinite; }
.pulse.bad { background: var(--spam); animation: none; }
@keyframes pulse { 70% { box-shadow: 0 0 0 8px rgba(93, 138, 58, 0); } 100% { box-shadow: 0 0 0 0 rgba(93, 138, 58, 0); } }
.scrim { position: fixed; inset: 0; background: rgba(20, 26, 12, .45); z-index: 45; opacity: 0; pointer-events: none; transition: opacity .3s ease; }
.scrim.show { opacity: 1; pointer-events: auto; }

/* Main */
.main { position: relative; z-index: 1; margin-left: var(--side-w); padding: calc(var(--hdr) + 26px) 32px 40px; min-height: 100vh; }
.page { display: none; max-width: 1180px; margin: 0 auto; }
.page.active { display: block; animation: fadeIn .45s ease; }
@keyframes fadeIn { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: none; } }
.page-title { margin-bottom: 20px; }
.page-title h2 { font-size: clamp(1.45rem, 2.6vw, 1.9rem); letter-spacing: -.02em; }
.page-title p { color: var(--muted); font-size: .93rem; }
.rise { animation: rise .55s ease both; }
@keyframes rise { from { opacity: 0; transform: translateY(22px); } to { opacity: 1; transform: none; } }
.card { background: var(--card); border: 1px solid var(--line); border-radius: 24px; padding: 24px; box-shadow: var(--shadow); }
.card h3 { font-size: 1.08rem; letter-spacing: -.01em; }
.card .sub { color: var(--muted); font-size: .85rem; margin-top: 2px; }
.card-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; flex-wrap: wrap; margin-bottom: 16px; }

/* Buttons */
.btn { border: none; cursor: pointer; border-radius: 999px; padding: 0 24px; height: 46px; font-weight: 700; font-size: .88rem; display: inline-flex; align-items: center; justify-content: center; gap: 9px; text-decoration: none; white-space: nowrap; }
.btn-primary { background: var(--sage); color: var(--btn-text); box-shadow: 0 9px 20px rgba(110, 139, 77, .35); }
.btn-primary:hover:not(:disabled) { transform: translateY(-2px); box-shadow: 0 13px 26px rgba(110, 139, 77, .45); background: #8fa86e; }
.btn-primary:disabled { opacity: .75; cursor: wait; }
.btn-ghost { background: transparent; color: var(--text); border: 1.5px solid var(--line); }
.btn-ghost:hover { background: var(--cream); transform: translateY(-1px); }
[data-theme="dark"] .btn-ghost:hover { background: var(--card-2); }
.btn-danger { background: var(--spam); color: #fff; }
.btn-danger:hover { transform: translateY(-2px); filter: brightness(1.05); }
.btn-sm { height: 36px; padding: 0 16px; font-size: .8rem; }
.spin { width: 17px; height: 17px; border: 3px solid rgba(31, 41, 22, .25); border-top-color: #1f2916; border-radius: 50%; animation: spin .75s linear infinite; display: none; }
.loading .spin { display: inline-block; }
@keyframes spin { to { transform: rotate(360deg); } }

/* Hero */
.hero { position: relative; overflow: hidden; display: grid; grid-template-columns: 1.3fr .7fr; align-items: center; gap: 10px; padding: 34px 38px; border: none;
  background: linear-gradient(120deg, #9AB17A 0%, #b3c58f 55%, #C3CC9B 100%); color: #1f2916; }
[data-theme="dark"] .hero { background: linear-gradient(120deg, #44553a 0%, #566a46 60%, #6b8057 100%); color: #f3f4e6; }
.hero h2 { font-size: clamp(1.6rem, 3.2vw, 2.4rem); letter-spacing: -.025em; line-height: 1.15; }
.hero p { margin: 10px 0 22px; max-width: 470px; opacity: .85; }
.hero .btn-primary { background: #fff; color: #2f3a22; box-shadow: 0 10px 22px rgba(47, 58, 34, .2); }
.hero .btn-primary:hover { background: var(--beige); }
[data-theme="dark"] .hero .btn-primary { background: var(--beige); }
.hero-art { justify-self: center; width: min(250px, 100%); animation: float 5s ease-in-out infinite; filter: drop-shadow(0 18px 24px rgba(47, 58, 34, .25)); }
@keyframes float { 0%, 100% { transform: translateY(0) rotate(-1.5deg); } 50% { transform: translateY(-12px) rotate(1.5deg); } }
.hero::after { content: ""; position: absolute; width: 260px; height: 260px; border-radius: 50%; background: rgba(255, 255, 255, .16); right: -60px; bottom: -110px; pointer-events: none; }

/* Stats */
.stats { display: grid; grid-template-columns: repeat(4, 1fr); gap: 18px; margin: 22px 0; }
.stat { display: flex; align-items: center; gap: 15px; padding: 20px; border-radius: 22px; background: var(--card); border: 1px solid var(--line); box-shadow: var(--shadow); }
.stat:hover { transform: translateY(-4px); }
.stat .si { width: 50px; height: 50px; border-radius: 16px; display: grid; place-items: center; flex-shrink: 0; }
.si.sage { background: var(--cream); color: #5b6340; } .si.spam { background: var(--spam-bg); color: var(--spam); } .si.ham { background: var(--ham-bg); color: var(--ham); } .si.acc { background: var(--sage); color: #1f2916; }
[data-theme="dark"] .si.sage { background: rgba(228, 223, 181, .15); color: var(--cream); }
.stat b { display: block; font-family: "Plus Jakarta Sans", sans-serif; font-size: 1.65rem; line-height: 1.1; letter-spacing: -.02em; }
.stat span { font-size: .78rem; color: var(--muted); font-weight: 600; }
.stat em { display: block; font-style: normal; font-size: .68rem; color: var(--muted); opacity: .85; margin-top: 2px; }

/* Layout helpers */
.two { display: grid; grid-template-columns: 1fr 1fr; gap: 22px; align-items: start; }
.two-wide { display: grid; grid-template-columns: 1.1fr .9fr; gap: 22px; align-items: start; }
.stack { display: grid; gap: 22px; }

/* Inputs */
.input, textarea.input, select.input { width: 100%; border-radius: 16px; border: 1.5px solid var(--line); background: var(--input); color: var(--text); font: inherit; font-size: .92rem; padding: 12px 16px; outline: none; }
.input:focus { border-color: var(--sage); box-shadow: 0 0 0 4px rgba(154, 177, 122, .25); }
textarea.input { resize: vertical; min-height: 170px; line-height: 1.6; }
textarea.big { min-height: 230px; }
select.input, input[type=date].input { height: 44px; padding: 0 14px; border-radius: 999px; }
.row { display: flex; align-items: center; gap: 12px; flex-wrap: wrap; }
.row.between { justify-content: space-between; }
.counter { font-size: .78rem; color: var(--muted); font-weight: 600; }
.counter.warn { color: var(--spam); }
.chips { display: flex; flex-wrap: wrap; gap: 8px; }
.chip { border: 1.5px dashed var(--line); background: transparent; border-radius: 999px; padding: 6px 13px; font-size: .76rem; font-weight: 600; color: var(--muted); cursor: pointer; }
.chip:hover { border-color: var(--sage); color: var(--text); background: var(--card-2); }
.field-err { color: var(--spam); font-size: .8rem; font-weight: 600; margin-top: 8px; display: none; }
.field-err.show { display: block; }

/* Badges */
.badge { display: inline-flex; align-items: center; gap: 6px; padding: 4px 12px; border-radius: 999px; font-size: .72rem; font-weight: 800; letter-spacing: .06em; }
.badge.spam { background: var(--spam-bg); color: var(--spam); } .badge.ham { background: var(--ham-bg); color: var(--ham); }
.badge i { width: 7px; height: 7px; border-radius: 50%; background: currentColor; }

/* Result */
.result-empty { text-align: center; color: var(--muted); padding: 34px 12px; }
.result-empty .art { width: 74px; height: 74px; border-radius: 24px; margin: 0 auto 14px; background: var(--cream); color: #5b6340; display: grid; place-items: center; }
[data-theme="dark"] .result-empty .art { background: rgba(228, 223, 181, .13); color: var(--cream); }
.result { animation: pop .6s cubic-bezier(.2, .9, .3, 1.2) both; }
@keyframes pop { from { opacity: 0; transform: scale(.94) translateY(16px); } to { opacity: 1; transform: none; } }
.r-top { display: flex; align-items: center; gap: 18px; padding: 18px; border-radius: 20px; }
.result.spam .r-top { background: var(--spam-bg); } .result.ham .r-top { background: var(--ham-bg); }
.gauge { position: relative; width: 112px; height: 112px; flex-shrink: 0; }
.gauge svg { width: 100%; height: 100%; transform: rotate(-90deg); }
.gauge circle { fill: none; stroke-width: 11; }
.gauge .bg { stroke: rgba(255, 255, 255, .6); } [data-theme="dark"] .gauge .bg { stroke: rgba(255, 255, 255, .12); }
.gauge .fg { stroke-linecap: round; stroke-dasharray: 314.16; stroke-dashoffset: 314.16; transition: stroke-dashoffset 1.1s cubic-bezier(.3, .8, .3, 1); }
.result.spam .fg { stroke: var(--spam); } .result.ham .fg { stroke: var(--ham); }
.gauge b { position: absolute; inset: 0; display: grid; place-items: center; font-family: "Plus Jakarta Sans", sans-serif; font-size: 1.35rem; text-align: center; line-height: 1.1; }
.gauge b small { display: block; font-size: .6rem; font-weight: 700; color: var(--muted); letter-spacing: .08em; text-transform: uppercase; }
.r-label { font-family: "Plus Jakarta Sans", sans-serif; font-size: 2rem; font-weight: 800; letter-spacing: -.02em; line-height: 1; display: flex; align-items: center; gap: 10px; }
.result.spam .r-label { color: var(--spam); } .result.ham .r-label { color: var(--ham); }
.r-label svg { width: 32px; height: 32px; }
.r-sub { color: var(--muted); font-size: .86rem; margin-top: 6px; font-weight: 500; }
.meter { margin: 16px 0 6px; }
.meter .lab { display: flex; justify-content: space-between; font-size: .72rem; font-weight: 700; color: var(--muted); margin-bottom: 6px; text-transform: uppercase; letter-spacing: .06em; }
.track { height: 10px; border-radius: 999px; background: var(--sage-l); overflow: hidden; position: relative; }
[data-theme="dark"] .track { background: rgba(228, 223, 181, .15); }
.track i { position: absolute; inset: 0 auto 0 0; width: 0; border-radius: 999px; transition: width 1.1s cubic-bezier(.3, .8, .3, 1); }
.track i.spam { background: var(--spam); } .track i.ham { background: var(--ham); }
.r-expl { margin: 14px 0; font-size: .9rem; }
.kw { display: flex; flex-wrap: wrap; gap: 7px; margin-bottom: 14px; }
.kw span { padding: 4px 11px; border-radius: 999px; font-size: .75rem; font-weight: 700; background: var(--card-2); border: 1px solid var(--line); }
.kw span em { font-style: normal; color: var(--muted); font-weight: 600; margin-left: 4px; }
.summary { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
.summary div { background: var(--card-2); border-radius: 14px; padding: 10px 14px; font-size: .78rem; }
.summary div.full { grid-column: 1 / -1; }
.summary small { display: block; color: var(--muted); font-weight: 700; font-size: .66rem; text-transform: uppercase; letter-spacing: .08em; }
.summary b { font-weight: 600; word-break: break-word; }
.note-line { margin-top: 10px; font-size: .78rem; color: var(--muted); }
.err-box { background: var(--spam-bg); color: var(--spam); border-radius: 16px; padding: 14px 16px; font-size: .88rem; font-weight: 600; animation: pop .4s ease both; }

/* Tables */
.tbl-wrap { overflow-x: auto; margin: 0 -8px; padding: 0 8px; }
table { width: 100%; border-collapse: collapse; min-width: 640px; }
th { text-align: left; font-size: .68rem; letter-spacing: .09em; text-transform: uppercase; color: var(--muted); font-weight: 700; padding: 10px 12px; border-bottom: 1.5px solid var(--line); white-space: nowrap; }
td { padding: 13px 12px; border-bottom: 1px solid var(--line); font-size: .86rem; vertical-align: middle; }
tr:last-child td { border-bottom: none; }
tbody tr:hover td { background: var(--card-2); }
.preview { max-width: 340px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-weight: 500; }
.conf-cell { font-weight: 700; white-space: nowrap; }
.when { color: var(--muted); font-size: .8rem; white-space: nowrap; }
.act { display: flex; gap: 6px; }
.act button { width: 34px; height: 34px; border-radius: 10px; border: 1.5px solid var(--line); background: transparent; cursor: pointer; display: grid; place-items: center; color: var(--text); }
.act button:hover { background: var(--cream); } [data-theme="dark"] .act button:hover { background: var(--card-2); }
.act button.del:hover { background: var(--spam-bg); color: var(--spam); border-color: transparent; }
.act svg { width: 16px; height: 16px; }
.link-btn { border: none; background: none; color: var(--ham); font-weight: 700; font-size: .8rem; cursor: pointer; padding: 6px 10px; border-radius: 10px; }
.link-btn:hover { background: var(--ham-bg); }
.empty-row { text-align: center; color: var(--muted); padding: 34px 10px !important; }
.pager { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; margin-top: 16px; font-size: .82rem; color: var(--muted); }
.pager .pages { display: flex; gap: 6px; }
.pager button { min-width: 36px; height: 36px; border-radius: 12px; border: 1.5px solid var(--line); background: transparent; cursor: pointer; font-weight: 700; font-size: .8rem; padding: 0 10px; }
.pager button:hover:not(:disabled) { background: var(--cream); } [data-theme="dark"] .pager button:hover:not(:disabled) { background: var(--card-2); }
.pager button.on { background: var(--sage); border-color: var(--sage); color: #1f2916; }
.pager button:disabled { opacity: .4; cursor: not-allowed; }
.filters { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-bottom: 18px; }
.filters .search-lite { position: relative; flex: 1 1 220px; }
.filters .search-lite svg { position: absolute; left: 14px; top: 50%; transform: translateY(-50%); width: 17px; height: 17px; color: var(--muted); }
.filters .search-lite input { padding-left: 40px; border-radius: 999px; height: 44px; }
.filters label { font-size: .72rem; font-weight: 700; color: var(--muted); display: flex; align-items: center; gap: 7px; }

/* Analytics */
.kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 18px; margin-bottom: 22px; }
.donut-wrap { display: flex; align-items: center; gap: 26px; flex-wrap: wrap; justify-content: center; }
.donut { position: relative; width: 190px; height: 190px; }
.donut svg { width: 100%; height: 100%; transform: rotate(-90deg); }
.donut circle { fill: none; stroke-width: 22; transition: stroke-width .25s ease, opacity .25s ease; }
.donut circle:hover { stroke-width: 26; }
.donut .center { position: absolute; inset: 0; display: grid; place-content: center; text-align: center; pointer-events: none; }
.donut .center b { font-family: "Plus Jakarta Sans", sans-serif; font-size: 1.9rem; line-height: 1; }
.donut .center small { color: var(--muted); font-size: .72rem; font-weight: 600; }
.legend { display: grid; gap: 12px; font-size: .88rem; }
.legend div { display: flex; align-items: center; gap: 10px; font-weight: 600; }
.legend i { width: 12px; height: 12px; border-radius: 4px; }
.legend i.spam { background: var(--spam); } .legend i.ham { background: var(--ham); }
.legend span { color: var(--muted); font-weight: 500; margin-left: auto; padding-left: 14px; }
.chart { position: relative; }
.chart svg { width: 100%; height: auto; display: block; overflow: visible; }
.chart .bar { cursor: pointer; transition: opacity .2s ease; }
.chart .bar:hover { opacity: .8; }
.chart text { fill: var(--muted); font-size: 10px; font-family: Inter, sans-serif; }
.chart line { stroke: var(--line); }
.tip { position: absolute; pointer-events: none; background: #2f3a22; color: #fff; font-size: .74rem; padding: 7px 11px; border-radius: 10px; transform: translate(-50%, -110%); opacity: 0; transition: opacity .15s ease; white-space: nowrap; z-index: 5; }
.tip.show { opacity: 1; }
.hbars { display: grid; gap: 14px; }
.hbars .lab { display: flex; justify-content: space-between; font-size: .8rem; font-weight: 600; margin-bottom: 5px; }
.hbars .lab span { color: var(--muted); }
.feed { display: grid; gap: 4px; }
.feed div { display: flex; align-items: center; gap: 12px; padding: 10px 6px; border-bottom: 1px solid var(--line); font-size: .84rem; }
.feed div:last-child { border-bottom: none; }
.feed .t { margin-left: auto; color: var(--muted); font-size: .74rem; white-space: nowrap; }
.feed .m { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: 55%; }
.empty-state { text-align: center; color: var(--muted); padding: 30px 14px; font-size: .88rem; }

/* About */
.about-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 22px; }
.about-grid ul { margin: 10px 0 0 18px; color: var(--muted); font-size: .88rem; }
.about-grid li { margin-bottom: 6px; } .about-grid li b { color: var(--text); }
.metric-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin: 14px 0; }
.metric { background: var(--card-2); border-radius: 18px; padding: 16px; text-align: center; }
.metric b { display: block; font-family: "Plus Jakarta Sans", sans-serif; font-size: 1.6rem; letter-spacing: -.02em; }
.metric small { color: var(--muted); font-weight: 700; font-size: .7rem; text-transform: uppercase; letter-spacing: .08em; }
.cm { display: grid; grid-template-columns: auto 1fr 1fr; gap: 6px; max-width: 360px; font-size: .8rem; text-align: center; margin-top: 10px; }
.cm div { padding: 12px 8px; border-radius: 12px; background: var(--card-2); font-weight: 700; }
.cm .h { background: transparent; color: var(--muted); font-size: .68rem; text-transform: uppercase; letter-spacing: .06em; }
.cm .g { background: var(--ham-bg); color: var(--ham); } .cm .r { background: var(--spam-bg); color: var(--spam); }
.pipeline { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-top: 12px; }
.pipeline span { background: var(--card-2); border: 1px solid var(--line); border-radius: 12px; padding: 8px 12px; font-size: .78rem; font-weight: 600; }
.pipeline svg { width: 16px; height: 16px; color: var(--muted); }
.caveat { margin-top: 12px; padding: 12px 14px; border-radius: 14px; background: var(--cream); color: #4b5330; font-size: .8rem; }
[data-theme="dark"] .caveat { background: rgba(228, 223, 181, .12); color: var(--cream); }
.mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: .8rem; }

/* Settings */
.set-row { display: flex; justify-content: space-between; align-items: center; gap: 18px; flex-wrap: wrap; padding: 16px 0; border-bottom: 1px solid var(--line); }
.set-row:last-child { border-bottom: none; }
.set-row b { display: block; font-size: .92rem; } .set-row small { color: var(--muted); font-size: .8rem; }
.set-row .input { width: 220px; }
.seg { display: inline-flex; background: var(--card-2); border-radius: 999px; padding: 4px; border: 1px solid var(--line); }
.seg button { border: none; background: transparent; border-radius: 999px; padding: 7px 16px; font-weight: 700; font-size: .78rem; cursor: pointer; color: var(--muted); }
.seg button.on { background: var(--sage); color: #1f2916; }
.switch { position: relative; width: 50px; height: 28px; border-radius: 999px; background: var(--sage-l); border: none; cursor: pointer; flex-shrink: 0; }
.switch::after { content: ""; position: absolute; top: 3px; left: 3px; width: 22px; height: 22px; border-radius: 50%; background: #fff; transition: transform .25s ease; box-shadow: 0 2px 6px rgba(0, 0, 0, .25); }
.switch.on { background: var(--sage); } .switch.on::after { transform: translateX(22px); }

/* Modal & toasts */
.overlay { position: fixed; inset: 0; z-index: 100; background: rgba(20, 26, 12, .55); backdrop-filter: blur(4px); display: none; align-items: center; justify-content: center; padding: 18px; }
.overlay.show { display: flex; animation: fadeOnly .25s ease; }
@keyframes fadeOnly { from { opacity: 0; } to { opacity: 1; } }
.modal { background: var(--card); color: var(--text); border-radius: 26px; width: min(600px, 100%); max-height: 90vh; overflow-y: auto; padding: 26px; box-shadow: 0 30px 80px rgba(0, 0, 0, .35); animation: pop .35s ease both; }
.modal h3 { font-size: 1.15rem; margin-bottom: 4px; }
.modal .msg-box { background: var(--card-2); border-radius: 16px; padding: 14px 16px; margin: 14px 0; font-size: .9rem; white-space: pre-wrap; word-break: break-word; max-height: 180px; overflow-y: auto; }
.modal .actions { display: flex; justify-content: flex-end; gap: 10px; margin-top: 18px; flex-wrap: wrap; }
.toasts { position: fixed; bottom: 22px; right: 22px; z-index: 120; display: grid; gap: 10px; width: min(360px, calc(100% - 36px)); }
.toast { display: flex; gap: 12px; padding: 14px 16px; border-radius: 16px; background: var(--card); color: var(--text); border-left: 5px solid var(--sage); box-shadow: var(--shadow); font-size: .86rem; font-weight: 600; animation: slideIn .4s ease; }
.toast.error { border-left-color: var(--spam); }
.toast.hide { opacity: 0; transform: translateX(30px); transition: all .35s ease; }
@keyframes slideIn { from { opacity: 0; transform: translateX(40px); } to { opacity: 1; transform: none; } }
.banner-err { background: var(--spam-bg); color: var(--spam); border-radius: 18px; padding: 14px 18px; margin-bottom: 18px; font-weight: 600; font-size: .88rem; display: none; }
.banner-err.show { display: block; }

/* Responsive */
@media (max-width: 1100px) { .stats, .kpis { grid-template-columns: repeat(2, 1fr); } .two, .two-wide { grid-template-columns: 1fr; } }
@media (max-width: 960px) {
  .menu-btn { display: grid; }
  .side { transform: translateX(-102%); transition: transform .35s ease; border-radius: 0 28px 28px 0; width: min(290px, 84vw); z-index: 70; top: 0; padding-top: 24px; }
  .side.open { transform: none; box-shadow: 0 0 60px rgba(0, 0, 0, .35); }
  .scrim { z-index: 65; }
  .main { margin-left: 0; padding: calc(var(--hdr) + 20px) 18px 34px; }
  .brand { width: auto; }
  .hero { grid-template-columns: 1fr; padding: 26px 24px; } .hero-art { display: none; }
  .about-grid { grid-template-columns: 1fr; } .metric-grid { grid-template-columns: repeat(2, 1fr); }
}
@media (max-width: 700px) {
  .search { display: none; } .profile span { display: none; } .profile { padding: 4px; }
  .head { padding: 0 14px; gap: 10px; } .drop { position: fixed; top: calc(var(--hdr) + 6px); right: 10px; left: 10px; width: auto; }
  .stats, .kpis { grid-template-columns: 1fr 1fr; gap: 12px; } .stat { flex-direction: column; align-items: flex-start; padding: 16px; } .stat b { font-size: 1.4rem; }
  .r-top { flex-direction: column; text-align: center; } .r-label { justify-content: center; }
  .card { padding: 18px; border-radius: 20px; } .summary { grid-template-columns: 1fr; }
}
@media (max-width: 420px) { .stats, .kpis { grid-template-columns: 1fr; } .brand b { font-size: 1rem; } }
.reduce-motion *, .reduce-motion *::before, .reduce-motion *::after { animation: none !important; transition: none !important; }
@media (prefers-reduced-motion: reduce) { * { animation: none !important; transition: none !important; } }
</style>
</head>
<body>
<svg width="0" height="0" style="position:absolute" aria-hidden="true">
<defs>
<symbol id="i-home" viewBox="0 0 24 24"><path d="M3 11l9-8 9 8"/><path d="M5 10v10h5v-6h4v6h5V10"/></symbol>
<symbol id="i-msg" viewBox="0 0 24 24"><path d="M21 12a8 8 0 0 1-11.6 7.1L4 20l1-4.6A8 8 0 1 1 21 12z"/><path d="M8.5 11h7M8.5 14h4"/></symbol>
<symbol id="i-clock" viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3.5 2"/></symbol>
<symbol id="i-chart" viewBox="0 0 24 24"><path d="M4 20V4"/><path d="M4 20h16"/><rect x="8" y="12" width="3" height="5" rx="1"/><rect x="13" y="8" width="3" height="9" rx="1"/><rect x="18" y="14" width="2" height="3" rx="1"/></symbol>
<symbol id="i-brain" viewBox="0 0 24 24"><rect x="5" y="5" width="14" height="14" rx="3"/><path d="M9 2v3M15 2v3M9 19v3M15 19v3M2 9h3M2 15h3M19 9h3M19 15h3"/><path d="M9.5 12h5M12 9.5v5"/></symbol>
<symbol id="i-gear" viewBox="0 0 24 24"><circle cx="12" cy="12" r="3.2"/><path d="M19.4 15a1.7 1.7 0 0 0 .3 1.9l.1.1a2 2 0 1 1-2.8 2.8l-.1-.1a1.7 1.7 0 0 0-1.9-.3 1.7 1.7 0 0 0-1 1.5V21a2 2 0 1 1-4 0v-.1a1.7 1.7 0 0 0-1.1-1.5 1.7 1.7 0 0 0-1.9.3l-.1.1a2 2 0 1 1-2.8-2.8l.1-.1a1.7 1.7 0 0 0 .3-1.9 1.7 1.7 0 0 0-1.5-1H3a2 2 0 1 1 0-4h.1a1.7 1.7 0 0 0 1.5-1.1 1.7 1.7 0 0 0-.3-1.9l-.1-.1a2 2 0 1 1 2.8-2.8l.1.1a1.7 1.7 0 0 0 1.9.3H9a1.7 1.7 0 0 0 1-1.5V3a2 2 0 1 1 4 0v.1a1.7 1.7 0 0 0 1 1.5 1.7 1.7 0 0 0 1.9-.3l.1-.1a2 2 0 1 1 2.8 2.8l-.1.1a1.7 1.7 0 0 0-.3 1.9V9a1.7 1.7 0 0 0 1.5 1H21a2 2 0 1 1 0 4h-.1a1.7 1.7 0 0 0-1.5 1z"/></symbol>
<symbol id="i-logout" viewBox="0 0 24 24"><path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4"/><path d="M16 17l5-5-5-5M21 12H9"/></symbol>
<symbol id="i-search" viewBox="0 0 24 24"><circle cx="11" cy="11" r="7"/><path d="M21 21l-4.3-4.3"/></symbol>
<symbol id="i-bell" viewBox="0 0 24 24"><path d="M18 8a6 6 0 1 0-12 0c0 7-3 9-3 9h18s-3-2-3-9"/><path d="M13.7 21a2 2 0 0 1-3.4 0"/></symbol>
<symbol id="i-sun" viewBox="0 0 24 24"><circle cx="12" cy="12" r="4.5"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></symbol>
<symbol id="i-moon" viewBox="0 0 24 24"><path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/></symbol>
<symbol id="i-menu" viewBox="0 0 24 24"><path d="M4 6h16M4 12h16M4 18h16"/></symbol>
<symbol id="i-shield" viewBox="0 0 24 24"><path d="M12 3l8 3v6c0 5-3.5 8.5-8 10-4.5-1.5-8-5-8-10V6z"/></symbol>
<symbol id="i-shield-ok" viewBox="0 0 24 24"><path d="M12 3l8 3v6c0 5-3.5 8.5-8 10-4.5-1.5-8-5-8-10V6z"/><path d="M8.5 12l2.5 2.5 4.5-5"/></symbol>
<symbol id="i-shield-bad" viewBox="0 0 24 24"><path d="M12 3l8 3v6c0 5-3.5 8.5-8 10-4.5-1.5-8-5-8-10V6z"/><path d="M12 8v5M12 16.2v.01"/></symbol>
<symbol id="i-trash" viewBox="0 0 24 24"><path d="M3 6h18M8 6V4h8v2M6 6l1 14h10l1-14M10 10v6M14 10v6"/></symbol>
<symbol id="i-eye" viewBox="0 0 24 24"><path d="M1.5 12S5.5 5 12 5s10.5 7 10.5 7-4 7-10.5 7S1.5 12 1.5 12z"/><circle cx="12" cy="12" r="3"/></symbol>
<symbol id="i-mail" viewBox="0 0 24 24"><rect x="3" y="5" width="18" height="14" rx="3"/><path d="M3.5 7l8.5 6 8.5-6"/></symbol>
<symbol id="i-check" viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M8 12.5l3 3 5-6"/></symbol>
<symbol id="i-alert" viewBox="0 0 24 24"><path d="M10.3 3.9L1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/><path d="M12 9v4M12 17v.01"/></symbol>
<symbol id="i-gauge" viewBox="0 0 24 24"><path d="M12 14l4-4"/><path d="M3.3 17a10 10 0 1 1 17.4 0"/></symbol>
<symbol id="i-arrow" viewBox="0 0 24 24"><path d="M5 12h14M13 6l6 6-6 6"/></symbol>
<symbol id="i-down" viewBox="0 0 24 24"><path d="M12 3v12M7 11l5 5 5-5M4 21h16"/></symbol>
<symbol id="i-info" viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M12 11v6M12 7.5v.01"/></symbol>
</defs>
</svg>

<div class="blob a"></div><div class="blob b"></div><div class="blob c"></div>

<header class="head">
  <button class="icon-btn menu-btn" id="menuBtn" type="button" aria-label="Open menu"><svg class="ic"><use href="#i-menu"/></svg></button>
  <a class="brand" href="#/dashboard" aria-label="SpamShield AI home">
    <span class="logo"><svg class="ic" style="width:23px;height:23px"><use href="#i-shield-ok"/></svg></span>
    <b>SpamShield <span>AI</span></b>
  </a>
  <div class="search">
    <svg class="ic"><use href="#i-search"/></svg>
    <input id="topSearch" type="search" placeholder="Search your analysed messages..." aria-label="Search history" autocomplete="off">
  </div>
  <div class="head-right">
    <button class="icon-btn theme-ic" id="themeBtn" type="button" aria-label="Toggle light and dark mode" title="Toggle theme">
      <svg class="ic sun"><use href="#i-sun"/></svg><svg class="ic moon"><use href="#i-moon"/></svg>
    </button>
    <div style="position:relative">
      <button class="icon-btn" id="bellBtn" type="button" aria-label="Notifications" aria-expanded="false">
        <svg class="ic"><use href="#i-bell"/></svg><span class="dot" id="bellDot">0</span>
      </button>
      <div class="drop" id="noteDrop" role="menu">
        <div class="drop-head">Notifications <button type="button" id="markRead">Mark all as read</button></div>
        <div class="notes" id="noteList"></div>
      </div>
    </div>
    <button class="profile" id="profileBtn" type="button" title="Open settings">
      <span class="avatar" id="avatar">G</span><span id="profileName">Guest</span>
    </button>
  </div>
</header>

<div class="scrim" id="scrim"></div>
<aside class="side" id="side">
  <small class="cap">Menu</small>
  <nav class="nav" id="nav">
    <a href="#/dashboard" data-page="dashboard"><svg class="ic"><use href="#i-home"/></svg>Dashboard</a>
    <a href="#/detect" data-page="detect"><svg class="ic"><use href="#i-msg"/></svg>Detect SMS</a>
    <a href="#/history" data-page="history"><svg class="ic"><use href="#i-clock"/></svg>Prediction History</a>
    <a href="#/analytics" data-page="analytics"><svg class="ic"><use href="#i-chart"/></svg>Analytics</a>
    <a href="#/about" data-page="about"><svg class="ic"><use href="#i-brain"/></svg>About Model</a>
    <a href="#/settings" data-page="settings"><svg class="ic"><use href="#i-gear"/></svg>Settings</a>
    <div class="sep"></div>
    <a href="#/logout" class="logout" id="logoutLink"><svg class="ic"><use href="#i-logout"/></svg>Logout</a>
  </nav>
  <div class="side-card">
    <b><span class="pulse" id="statusDot"></span><span id="statusText">Checking model...</span></b>
    <span id="statusSub">Recurrent neural network</span>
  </div>
</aside>

<main class="main">
  <!-- ============ DASHBOARD ============ -->
  <section class="page" id="page-dashboard">
    <div class="banner-err" id="modelBanner"></div>
    <div class="card hero rise">
      <div>
        <h2>Welcome to SpamShield AI</h2>
        <p>Stay protected from unwanted messages with intelligent SMS classification.</p>
        <button class="btn btn-primary" type="button" id="heroBtn">Analyze New Message <svg class="ic"><use href="#i-arrow"/></svg></button>
      </div>
      <svg class="hero-art" viewBox="0 0 260 300" aria-hidden="true">
        <rect x="52" y="14" width="136" height="260" rx="26" fill="#2f3a22"/>
        <rect x="60" y="24" width="120" height="240" rx="19" fill="#FBE8CE"/>
        <rect x="95" y="30" width="50" height="9" rx="4.5" fill="#2f3a22"/>
        <rect x="72" y="56" width="84" height="30" rx="12" fill="#fff"/><rect x="80" y="66" width="50" height="5" rx="2.5" fill="#C3CC9B"/><rect x="80" y="75" width="34" height="5" rx="2.5" fill="#E4DFB5"/>
        <rect x="86" y="96" width="84" height="30" rx="12" fill="#B5654D"/><rect x="94" y="106" width="52" height="5" rx="2.5" fill="#f6d2c6"/><rect x="94" y="115" width="30" height="5" rx="2.5" fill="#f1b9a8"/>
        <rect x="72" y="136" width="70" height="30" rx="12" fill="#fff"/><rect x="80" y="146" width="44" height="5" rx="2.5" fill="#C3CC9B"/><rect x="80" y="155" width="26" height="5" rx="2.5" fill="#E4DFB5"/>
        <circle cx="196" cy="62" r="19" fill="#B5654D"/><text x="196" y="69" text-anchor="middle" font-size="20" font-weight="800" fill="#fff" font-family="Inter,sans-serif">3</text>
        <path d="M142 168l46 17v33c0 28-19 46-46 56-27-10-46-28-46-56v-33z" fill="#9AB17A" stroke="#fff" stroke-width="7" stroke-linejoin="round"/>
        <path d="M121 224l16 16 28-32" fill="none" stroke="#fff" stroke-width="9" stroke-linecap="round" stroke-linejoin="round"/>
        <circle cx="30" cy="120" r="7" fill="#E4DFB5"/><circle cx="224" cy="150" r="5" fill="#fff" opacity=".8"/><circle cx="214" cy="228" r="9" fill="#C3CC9B"/>
      </svg>
    </div>

    <div class="stats">
      <div class="stat rise" style="animation-delay:.05s"><div class="si sage"><svg class="ic"><use href="#i-mail"/></svg></div><div><b data-count="total">0</b><span>Total Messages Analyzed</span><em>Your session</em></div></div>
      <div class="stat rise" style="animation-delay:.12s"><div class="si spam"><svg class="ic"><use href="#i-shield-bad"/></svg></div><div><b data-count="spam">0</b><span>Spam Messages Detected</span><em>Your session</em></div></div>
      <div class="stat rise" style="animation-delay:.19s"><div class="si ham"><svg class="ic"><use href="#i-shield-ok"/></svg></div><div><b data-count="ham">0</b><span>Safe Messages Identified</span><em>Your session</em></div></div>
      <div class="stat rise" style="animation-delay:.26s"><div class="si acc"><svg class="ic"><use href="#i-gauge"/></svg></div><div><b data-count="acc">&ndash;</b><span>Detection Accuracy</span><em>Model evaluation (public dataset)</em></div></div>
    </div>

    <div class="card rise" style="animation-delay:.3s">
      <div class="card-head"><div><h3>Analyze an SMS</h3><p class="sub">Paste any SMS below. The trained RNN classifies it as Spam or Ham.</p></div></div>
      <textarea class="input" id="dMsg" maxlength="1000" placeholder="Paste your SMS message here..." aria-label="SMS message"></textarea>
      <div class="field-err" id="dErr"></div>
      <div class="row between" style="margin-top:14px">
        <span class="counter" id="dCount">0 / 1000</span>
        <div class="row">
          <button class="btn btn-ghost" type="button" id="dClear">Clear</button>
          <button class="btn btn-primary" type="button" id="dGo"><span class="spin"></span><span class="t">Analyze Message</span></button>
        </div>
      </div>
      <div id="dResult" style="margin-top:18px"></div>
    </div>

    <div class="card rise" style="animation-delay:.36s; margin-top:22px">
      <div class="card-head"><div><h3>Recent Predictions</h3><p class="sub">Your latest five analysed messages</p></div><a class="btn btn-ghost btn-sm" href="#/history">View all</a></div>
      <div class="tbl-wrap">
        <table>
          <thead><tr><th>Message Preview</th><th>Prediction</th><th>Confidence</th><th>Date &amp; Time</th><th>Details</th></tr></thead>
          <tbody id="recentBody"></tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- ============ DETECT ============ -->
  <section class="page" id="page-detect">
    <div class="page-title"><h2>Detect SMS</h2><p>Paste a text message and let the model decide whether it is spam.</p></div>
    <div class="two">
      <div class="card rise">
        <h3>Message</h3><p class="sub">Up to 1000 characters. Your text is only used for this prediction and your private history.</p>
        <textarea class="input big" id="tMsg" maxlength="1000" placeholder="Paste your SMS message here..." style="margin-top:14px" aria-label="SMS message"></textarea>
        <div class="field-err" id="tErr"></div>
        <div class="row between" style="margin-top:14px">
          <span class="counter" id="tCount">0 / 1000</span>
          <div class="row">
            <button class="btn btn-ghost" type="button" id="tReset">Reset</button>
            <button class="btn btn-primary" type="button" id="tGo"><span class="spin"></span><span class="t">Analyze Message</span></button>
          </div>
        </div>
        <div style="margin-top:18px"><div class="counter" style="margin-bottom:8px">Need a quick test? Fill the box with an example (the result is still predicted by the model):</div>
          <div class="chips"><button class="chip" type="button" data-ex="spam">Try a spam-style example</button><button class="chip" type="button" data-ex="ham">Try a normal message</button></div></div>
      </div>
      <div class="card rise" style="animation-delay:.1s">
        <h3>Prediction Result</h3><p class="sub" style="margin-bottom:14px">The classification appears here.</p>
        <div id="tResult"><div class="result-empty"><div class="art"><svg class="ic" style="width:34px;height:34px"><use href="#i-shield"/></svg></div>Paste a message and press <b>Analyze Message</b>.</div></div>
      </div>
    </div>
  </section>

  <!-- ============ HISTORY ============ -->
  <section class="page" id="page-history">
    <div class="page-title"><h2>Prediction History</h2><p>Every message you analysed in this browser session.</p></div>
    <div class="card rise">
      <div class="filters">
        <div class="search-lite"><svg class="ic"><use href="#i-search"/></svg><input class="input" id="hSearch" type="search" placeholder="Search messages..." aria-label="Search messages"></div>
        <select class="input" id="hLabel" style="width:auto" aria-label="Filter by prediction"><option value="all">All predictions</option><option value="spam">Spam only</option><option value="ham">Ham only</option></select>
        <label>From <input class="input" id="hFrom" type="date" style="width:auto"></label>
        <label>To <input class="input" id="hTo" type="date" style="width:auto"></label>
        <select class="input" id="hSort" style="width:auto" aria-label="Sort order"><option value="newest">Newest first</option><option value="oldest">Oldest first</option></select>
        <button class="btn btn-ghost btn-sm" type="button" id="hReset">Reset filters</button>
      </div>
      <div class="tbl-wrap">
        <table>
          <thead><tr><th>#</th><th>Message</th><th>Prediction</th><th>Confidence</th><th>Date &amp; Time</th><th>Actions</th></tr></thead>
          <tbody id="histBody"></tbody>
        </table>
      </div>
      <div class="pager"><span id="pagerInfo"></span><div class="pages" id="pagerBtns"></div></div>
      <div class="row" style="margin-top:18px; justify-content:flex-end">
        <a class="btn btn-ghost btn-sm" href="/api/export.csv"><svg class="ic" style="width:16px;height:16px"><use href="#i-down"/></svg>Export CSV</a>
        <button class="btn btn-danger btn-sm" type="button" id="hClear"><svg class="ic" style="width:16px;height:16px"><use href="#i-trash"/></svg>Clear all history</button>
      </div>
    </div>
  </section>

  <!-- ============ ANALYTICS ============ -->
  <section class="page" id="page-analytics">
    <div class="page-title"><h2>Analytics</h2><p>Calculated from your real prediction history.</p></div>
    <div class="kpis">
      <div class="stat rise"><div class="si sage"><svg class="ic"><use href="#i-mail"/></svg></div><div><b id="aTotal">0</b><span>Total analysed</span></div></div>
      <div class="stat rise" style="animation-delay:.06s"><div class="si spam"><svg class="ic"><use href="#i-shield-bad"/></svg></div><div><b id="aSpam">0</b><span>Spam detected</span></div></div>
      <div class="stat rise" style="animation-delay:.12s"><div class="si ham"><svg class="ic"><use href="#i-shield-ok"/></svg></div><div><b id="aHam">0</b><span>Ham identified</span></div></div>
      <div class="stat rise" style="animation-delay:.18s"><div class="si acc"><svg class="ic"><use href="#i-gauge"/></svg></div><div><b id="aPct">&ndash;</b><span>Spam detection rate</span><em>Share of analysed messages flagged</em></div></div>
    </div>
    <div class="two">
      <div class="card rise"><div class="card-head"><div><h3>Spam vs Ham</h3><p class="sub">Distribution of your predictions</p></div></div><div id="aDonut"></div></div>
      <div class="card rise" style="animation-delay:.08s"><div class="card-head"><div><h3>Average confidence</h3><p class="sub">Mean model confidence per class</p></div></div><div id="aConf"></div>
        <div style="margin-top:22px"><h3 style="font-size:.95rem">Confidence distribution</h3><div class="chart" id="aDist" style="margin-top:10px"></div></div></div>
    </div>
    <div class="card rise" style="margin-top:22px"><div class="card-head"><div><h3>Prediction trend</h3><p class="sub">Messages analysed per day (last 14 days)</p></div>
      <div class="row"><span class="legend" style="display:flex;gap:16px;grid-auto-flow:column"><div><i class="spam"></i>Spam</div><div><i class="ham"></i>Ham</div></span></div></div>
      <div class="chart" id="aTrend"></div></div>
    <div class="card rise" style="margin-top:22px"><div class="card-head"><div><h3>Recent activity</h3><p class="sub">Your latest classifications</p></div></div><div class="feed" id="aFeed"></div></div>
  </section>

  <!-- ============ ABOUT ============ -->
  <section class="page" id="page-about">
    <div class="page-title"><h2>About the Model</h2><p>How SpamShield AI decides whether an SMS is spam.</p></div>
    <div class="banner-err" id="aboutBanner"></div>
    <div class="about-grid">
      <div class="card rise"><h3>Project overview</h3><p class="sub" style="margin-top:8px">SpamShield AI classifies an SMS as <b>Spam</b> or <b>Ham</b> (legitimate) using a recurrent neural network trained for binary text classification. It returns the predicted class and the model's own confidence. Nothing is randomised or simulated.</p></div>
      <div class="card rise" style="animation-delay:.05s"><h3>Dataset</h3>
        <ul id="datasetList"></ul></div>
      <div class="card rise" style="animation-delay:.1s"><h3>Text preprocessing &amp; tokenization</h3>
        <ul>
          <li>Text is converted to <b>lowercase</b>.</li>
          <li>Punctuation (Keras default filters) is removed and the text is split on spaces.</li>
          <li>The saved <b>Keras Tokenizer</b> maps each word to an integer; only the top <b id="vocabUsed">5,000</b> words are kept and unknown words are dropped.</li>
          <li>The last <b id="maxLen">50</b> word ids are kept and shorter messages are <b>zero-padded at the front</b>.</li>
        </ul>
        <div class="pipeline"><span>SMS text</span><svg class="ic"><use href="#i-arrow"/></svg><span>Tokenizer</span><svg class="ic"><use href="#i-arrow"/></svg><span>Pad to 50</span><svg class="ic"><use href="#i-arrow"/></svg><span>RNN</span><svg class="ic"><use href="#i-arrow"/></svg><span>Spam / Ham</span></div></div>
      <div class="card rise" style="animation-delay:.15s"><h3>Algorithm &amp; architecture</h3>
        <ul id="archList"></ul></div>
    </div>
    <div class="card rise" style="margin-top:22px"><h3>Model evaluation</h3><p class="sub" id="evalSub"></p>
      <div class="metric-grid" id="metricGrid"></div>
      <div class="two" style="margin-top:6px"><div><b style="font-size:.85rem">Confusion matrix</b><div class="cm" id="cmGrid"></div></div><div class="caveat" id="evalCaveat"></div></div>
    </div>
  </section>

  <!-- ============ SETTINGS ============ -->
  <section class="page" id="page-settings">
    <div class="page-title"><h2>Settings</h2><p>Personalise SpamShield AI. Preferences are stored in this browser.</p></div>
    <div class="card rise">
      <div class="set-row"><div><b>Display name</b><small>Shown in the top bar</small></div><input class="input" id="setName" maxlength="24" placeholder="Your name" aria-label="Display name"></div>
      <div class="set-row"><div><b>Theme</b><small>Light or dark appearance</small></div><div class="seg" id="setTheme"><button type="button" data-t="light">Light</button><button type="button" data-t="dark">Dark</button></div></div>
      <div class="set-row"><div><b>Reduce animations</b><small>Turns off motion effects</small></div><button class="switch" type="button" id="setMotion" role="switch" aria-label="Reduce animations" aria-checked="false"></button></div>
      <div class="set-row"><div><b>History rows per page</b><small>Used on the Prediction History page</small></div><select class="input" id="setPer" style="width:120px" aria-label="Rows per page"><option>5</option><option>10</option><option>20</option></select></div>
      <div class="set-row"><div><b>Export history</b><small>Download your predictions as a CSV file</small></div><a class="btn btn-ghost btn-sm" href="/api/export.csv"><svg class="ic" style="width:16px;height:16px"><use href="#i-down"/></svg>Download CSV</a></div>
      <div class="set-row"><div><b>Clear prediction history</b><small>Permanently deletes every saved prediction</small></div><button class="btn btn-danger btn-sm" type="button" id="setClear">Clear history</button></div>
    </div>
  </section>
</main>

<div class="overlay" id="overlay"><div class="modal" id="modal" role="dialog" aria-modal="true"></div></div>
<div class="toasts" id="toasts" aria-live="polite"></div>
<script>
(function () {
  "use strict";

  /* ---------- helpers ---------- */
  var $ = function (s, r) { return (r || document).querySelector(s); };
  var $$ = function (s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); };
  var NS = "http://www.w3.org/2000/svg";

  function h(tag, props, kids) {
    var e = document.createElement(tag);
    if (props) for (var k in props) {
      if (k === "class") e.className = props[k];
      else if (k === "text") e.textContent = props[k];
      else if (k.slice(0, 2) === "on") e.addEventListener(k.slice(2), props[k]);
      else e.setAttribute(k, props[k]);
    }
    (kids || []).forEach(function (c) { if (c != null) e.appendChild(typeof c === "string" ? document.createTextNode(c) : c); });
    return e;
  }
  function icon(id, style) {
    var s = document.createElementNS(NS, "svg");
    s.setAttribute("class", "ic");
    if (style) s.setAttribute("style", style);
    var u = document.createElementNS(NS, "use");
    u.setAttribute("href", "#" + id);
    s.appendChild(u);
    return s;
  }
  function svgEl(tag, attrs) {
    var e = document.createElementNS(NS, tag);
    for (var k in attrs) e.setAttribute(k, attrs[k]);
    return e;
  }
  function clear(node) { while (node.firstChild) node.removeChild(node.firstChild); }
  function fmtDate(iso) {
    var d = new Date(iso);
    if (isNaN(d)) return iso;
    return d.toLocaleString([], { day: "2-digit", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit" });
  }
  function fmtShortDay(d) { return d.toLocaleDateString([], { day: "numeric", month: "short" }); }
  function pct(n) { n = Number(n); if (n >= 99.95 && n < 100) return ">99.9%"; if (n > 0 && n <= 0.05) return "<0.1%"; return n.toFixed(1) + "%"; }
  function pad2(n) { return (n < 10 ? "0" : "") + n; }
  function dayKey(d) { return d.getFullYear() + "-" + pad2(d.getMonth() + 1) + "-" + pad2(d.getDate()); }

  function api(path, opts) {
    opts = opts || {};
    var init = { method: opts.method || "GET", credentials: "same-origin", headers: {} };
    if (opts.body !== undefined) { init.body = JSON.stringify(opts.body); init.headers["Content-Type"] = "application/json"; }
    return fetch(path, init).then(function (res) {
      return res.json().catch(function () { return null; }).then(function (data) {
        if (!res.ok) throw new Error((data && data.error) || ("Request failed (" + res.status + ")"));
        return data;
      });
    });
  }

  function store(key, val) { try { if (val === undefined) return localStorage.getItem(key); localStorage.setItem(key, val); } catch (e) {} return null; }

  /* ---------- state ---------- */
  var state = { model: null, stats: null, current: "dashboard", notes: [], histPage: 1 };

  /* ---------- toasts ---------- */
  function toast(msg, type) {
    var t = h("div", { class: "toast" + (type === "error" ? " error" : "") }, [msg]);
    $("#toasts").appendChild(t);
    setTimeout(function () { t.classList.add("hide"); setTimeout(function () { if (t.parentNode) t.parentNode.removeChild(t); }, 400); }, 4200);
  }

  /* ---------- modal ---------- */
  function openModal(nodes) {
    var m = $("#modal"); clear(m);
    nodes.forEach(function (n) { m.appendChild(n); });
    $("#overlay").classList.add("show");
  }
  function closeModal() { $("#overlay").classList.remove("show"); }
  function confirmBox(title, text, okText, onOk, danger) {
    openModal([
      h("h3", { text: title }),
      h("p", { class: "sub", text: text, style: "margin-top:8px;font-size:.9rem" }),
      h("div", { class: "actions" }, [
        h("button", { class: "btn btn-ghost", type: "button", text: "Cancel", onclick: closeModal }),
        h("button", { class: "btn " + (danger === false ? "btn-primary" : "btn-danger"), type: "button", text: okText, onclick: function () { closeModal(); onOk(); } })
      ])
    ]);
  }
  $("#overlay").addEventListener("click", function (e) { if (e.target === this) closeModal(); });

  /* ---------- theme, motion, name ---------- */
  function setTheme(t) {
    document.documentElement.setAttribute("data-theme", t);
    store("spamshield-theme", t);
    $$("#setTheme button").forEach(function (b) { b.classList.toggle("on", b.getAttribute("data-t") === t); });
  }
  $("#themeBtn").addEventListener("click", function () {
    setTheme(document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark");
  });
  $$("#setTheme button").forEach(function (b) { b.addEventListener("click", function () { setTheme(b.getAttribute("data-t")); }); });

  function setMotion(reduced) {
    document.documentElement.classList.toggle("reduce-motion", reduced);
    store("spamshield-motion", reduced ? "reduced" : "full");
    var sw = $("#setMotion"); sw.classList.toggle("on", reduced); sw.setAttribute("aria-checked", reduced ? "true" : "false");
  }
  $("#setMotion").addEventListener("click", function () { setMotion(!document.documentElement.classList.contains("reduce-motion")); });

  function applyName() {
    var n = (store("spamshield-name") || "").trim() || "Guest";
    $("#profileName").textContent = n;
    $("#avatar").textContent = n.charAt(0).toUpperCase();
    $("#setName").value = n === "Guest" ? "" : n;
  }
  $("#setName").addEventListener("input", function () { store("spamshield-name", this.value.trim()); applyName(); });
  $("#profileBtn").addEventListener("click", function () { location.hash = "#/settings"; });

  function perPage() { var v = parseInt(store("spamshield-perpage"), 10); return [5, 10, 20].indexOf(v) >= 0 ? v : 10; }
  $("#setPer").value = String(perPage());
  $("#setPer").addEventListener("change", function () { store("spamshield-perpage", this.value); state.histPage = 1; toast("Rows per page set to " + this.value); });

  /* ---------- notifications ---------- */
  function addNote(kind, title, text) {
    state.notes.unshift({ kind: kind, title: title, text: text, time: new Date(), unread: true });
    if (state.notes.length > 30) state.notes.pop();
    renderNotes();
  }
  function renderNotes() {
    var list = $("#noteList"); clear(list);
    var unread = state.notes.filter(function (n) { return n.unread; }).length;
    var dot = $("#bellDot"); dot.textContent = unread > 9 ? "9+" : unread; dot.classList.toggle("show", unread > 0);
    if (!state.notes.length) { list.appendChild(h("div", { class: "note-empty", text: "No notifications yet." })); return; }
    state.notes.forEach(function (n) {
      var ic = h("i", { class: n.kind }, [icon(n.kind === "spam" ? "i-alert" : n.kind === "ok" ? "i-check" : "i-info", "width:17px;height:17px")]);
      list.appendChild(h("div", { class: "note" + (n.unread ? " unread" : "") }, [ic,
        h("div", null, [h("b", { text: n.title }), h("span", { text: n.text }), h("small", { text: n.time.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }) })])]));
    });
  }
  function toggleDrop(open) {
    var d = $("#noteDrop"), want = open === undefined ? !d.classList.contains("open") : open;
    d.classList.toggle("open", want); $("#bellBtn").setAttribute("aria-expanded", want ? "true" : "false");
  }
  $("#bellBtn").addEventListener("click", function (e) { e.stopPropagation(); toggleDrop(); });
  $("#noteDrop").addEventListener("click", function (e) { e.stopPropagation(); });
  $("#markRead").addEventListener("click", function () { state.notes.forEach(function (n) { n.unread = false; }); renderNotes(); });
  document.addEventListener("click", function () { toggleDrop(false); });
  document.addEventListener("keydown", function (e) { if (e.key === "Escape") { closeModal(); toggleDrop(false); closeMenu(); } });

  /* ---------- mobile menu ---------- */
  function closeMenu() { $("#side").classList.remove("open"); $("#scrim").classList.remove("show"); }
  $("#menuBtn").addEventListener("click", function () { $("#side").classList.add("open"); $("#scrim").classList.add("show"); });
  $("#scrim").addEventListener("click", closeMenu);

  /* ---------- animated numbers ---------- */
  function animateNumber(el, to, decimals, suffix) {
    decimals = decimals || 0; suffix = suffix || "";
    var from = parseFloat(el.getAttribute("data-val")) || 0;
    el.setAttribute("data-val", to);
    if (document.documentElement.classList.contains("reduce-motion")) { el.textContent = to.toFixed(decimals) + suffix; return; }
    var start = null, dur = 900;
    function step(ts) {
      if (start === null) start = ts;
      var p = Math.min(1, (ts - start) / dur), e = 1 - Math.pow(1 - p, 3);
      el.textContent = (from + (to - from) * e).toFixed(decimals) + suffix;
      if (p < 1) requestAnimationFrame(step);
    }
    requestAnimationFrame(step);
  }

  /* ---------- result rendering ---------- */
  function renderResult(box, rec, opts) {
    opts = opts || {};
    clear(box);
    var spam = rec.label === "SPAM", cls = spam ? "spam" : "ham", C = 314.16;
    var gaugeFg = svgEl("circle", { class: "fg", cx: 60, cy: 60, r: 50 });
    var gauge = h("div", { class: "gauge" });
    var gs = svgEl("svg", { viewBox: "0 0 120 120" });
    gs.appendChild(svgEl("circle", { class: "bg", cx: 60, cy: 60, r: 50 })); gs.appendChild(gaugeFg);
    gauge.appendChild(gs);
    gauge.appendChild(h("b", null, [h("span", null, [pct(rec.confidence).replace(">99.9%", "99.9%+"), h("small", { text: "confidence" })])]));

    var label = h("div", { class: "r-label" }, [icon(spam ? "i-shield-bad" : "i-shield-ok"), spam ? "SPAM" : "HAM"]);
    var sub = h("div", { class: "r-sub", text: spam ? "Spam message detected" : "Legitimate message (safe)" });
    var top = h("div", { class: "r-top" }, [gauge, h("div", null, [label, sub, h("div", { style: "margin-top:10px" }, [h("span", { class: "badge " + cls }, [h("i"), rec.level + " confidence"])])])]);

    var bar = h("i", { class: cls });
    var meter = h("div", { class: "meter" }, [
      h("div", { class: "lab" }, [h("span", { text: "Spam probability" }), h("span", { text: pct(rec.spam_probability) })]),
      h("div", { class: "track" }, [bar])
    ]);

    var wrap = h("div", { class: "result " + cls }, [top, meter, h("p", { class: "r-expl", text: rec.explanation })]);

    if (rec.keywords && rec.keywords.length) {
      var kw = h("div", { class: "kw" });
      rec.keywords.forEach(function (k) { kw.appendChild(h("span", null, [k.word, h("em", { text: k.impact + "%" })])); });
      wrap.appendChild(h("div", { class: "counter", style: "margin-bottom:8px", text: "Most influential words (share of the evidence)" }));
      wrap.appendChild(kw);
    }

    var items = [];
    if (opts.preview) {
      var pv = rec.message.length > 140 ? rec.message.slice(0, 140) + "..." : rec.message;
      items.push(h("div", { class: "full" }, [h("small", { text: "Message summary" }), h("b", { text: pv })]));
    }
    items.push(h("div", null, [h("small", { text: "Prediction" }), h("b", { text: rec.label })]));
    items.push(h("div", null, [h("small", { text: "Analysed at" }), h("b", { text: fmtDate(rec.created_at) })]));
    items.push(h("div", null, [h("small", { text: "Length" }), h("b", { text: rec.message.length + " characters, " + rec.words_total + " words" })]));
    items.push(h("div", null, [h("small", { text: "Recognised words" }), h("b", { text: rec.words_known + " of " + rec.words_total })]));
    if (!opts.compact) wrap.appendChild(h("div", { class: "summary" }, items));

    var notes = [];
    if (rec.truncated) notes.push("Only the last 50 recognised words were used by the model.");
    if (rec.words_known < rec.words_total) notes.push((rec.words_total - rec.words_known) + " word(s) are outside the model's vocabulary and were ignored.");
    if (notes.length && !opts.compact) wrap.appendChild(h("p", { class: "note-line", text: notes.join(" ") }));

    box.appendChild(wrap);
    requestAnimationFrame(function () { requestAnimationFrame(function () {
      gaugeFg.style.strokeDashoffset = String(C * (1 - rec.confidence / 100));
      bar.style.width = rec.spam_probability + "%";
    }); });
  }

  /* ---------- analyze flow ---------- */
  function wireCounter(input, counter) {
    function upd() {
      var n = input.value.length; counter.textContent = n + " / 1000"; counter.classList.toggle("warn", n >= 900);
    }
    input.addEventListener("input", upd); upd(); return upd;
  }

  function runAnalyze(cfg) {
    var text = cfg.input.value.trim();
    cfg.err.classList.remove("show");
    if (!text) { cfg.err.textContent = "Please paste an SMS message first."; cfg.err.classList.add("show"); cfg.input.focus(); return; }
    cfg.btn.disabled = true; cfg.btn.classList.add("loading"); cfg.btn.querySelector(".t").textContent = "Analyzing...";
    api("/api/predict", { method: "POST", body: { message: text } })
      .then(function (rec) {
        renderResult(cfg.result, rec, { compact: cfg.compact, preview: cfg.preview });
        afterPredict(rec);
      })
      .catch(function (e) {
        clear(cfg.result);
        cfg.result.appendChild(h("div", { class: "err-box", text: e.message }));
        toast(e.message, "error");
      })
      .then(function () { cfg.btn.disabled = false; cfg.btn.classList.remove("loading"); cfg.btn.querySelector(".t").textContent = "Analyze Message"; });
  }

  function afterPredict(rec) {
    if (rec.label === "SPAM") {
      var pv = rec.message.length > 60 ? rec.message.slice(0, 60) + "..." : rec.message;
      addNote("spam", "Spam detected (" + pct(rec.confidence) + ")", pv);
    }
    loadStats(); if (state.current === "dashboard") loadRecent();
  }

  var examples = {
    spam: "WINNER!! You have been selected to receive a free prize. Call now on 09061701461 to claim your cash reward. Claim code KL341. Valid 12 hours only.",
    ham: "Hey, I will be late for dinner tonight. Can you start without me? I will call you when I leave the office."
  };

  /* dashboard analyzer */
  var dUpd = wireCounter($("#dMsg"), $("#dCount"));
  $("#dGo").addEventListener("click", function () {
    runAnalyze({ input: $("#dMsg"), err: $("#dErr"), btn: $("#dGo"), result: $("#dResult"), compact: true });
  });
  $("#dClear").addEventListener("click", function () { $("#dMsg").value = ""; dUpd(); clear($("#dResult")); $("#dErr").classList.remove("show"); $("#dMsg").focus(); });
  $("#heroBtn").addEventListener("click", function () { location.hash = "#/detect"; setTimeout(function () { $("#tMsg").focus(); }, 80); });

  /* detect page analyzer */
  var tUpd = wireCounter($("#tMsg"), $("#tCount"));
  var tEmpty = $("#tResult").innerHTML;
  $("#tGo").addEventListener("click", function () {
    runAnalyze({ input: $("#tMsg"), err: $("#tErr"), btn: $("#tGo"), result: $("#tResult"), preview: true });
  });
  $("#tReset").addEventListener("click", function () { $("#tMsg").value = ""; tUpd(); $("#tResult").innerHTML = tEmpty; $("#tErr").classList.remove("show"); $("#tMsg").focus(); });
  $$("[data-ex]").forEach(function (b) { b.addEventListener("click", function () { $("#tMsg").value = examples[b.getAttribute("data-ex")]; tUpd(); $("#tMsg").focus(); }); });
  [["#dMsg", "#dGo"], ["#tMsg", "#tGo"]].forEach(function (p) {
    $(p[0]).addEventListener("keydown", function (e) { if ((e.ctrlKey || e.metaKey) && e.key === "Enter") $(p[1]).click(); });
  });

  /* ---------- details modal ---------- */
  function openDetails(rec) {
    var res = h("div");
    renderResult(res, rec, { compact: false });
    openModal([
      h("h3", { text: "Message details" }),
      h("p", { class: "sub", text: "Analysed " + fmtDate(rec.created_at) }),
      h("div", { class: "msg-box", text: rec.message }),
      res,
      h("div", { class: "actions" }, [h("button", { class: "btn btn-primary btn-sm", type: "button", text: "Close", onclick: closeModal })])
    ]);
  }

  function badge(label) { return h("span", { class: "badge " + label.toLowerCase() }, [h("i"), label]); }

  /* ---------- dashboard data ---------- */
  function loadStats() {
    return api("/api/stats").then(function (s) {
      state.stats = s;
      animateNumber($('[data-count="total"]'), s.total);
      animateNumber($('[data-count="spam"]'), s.spam);
      animateNumber($('[data-count="ham"]'), s.ham);
      if (state.current === "analytics") renderAnalytics();
    }).catch(function () {});
  }
  function loadRecent() {
    return api("/api/history?per_page=5&sort=newest").then(function (d) {
      var body = $("#recentBody"); clear(body);
      if (!d.items.length) { body.appendChild(h("tr", null, [h("td", { class: "empty-row", colspan: "5", text: "No messages analysed yet. Paste an SMS above to get started." })])); return; }
      d.items.forEach(function (r) {
        body.appendChild(h("tr", null, [
          h("td", null, [h("div", { class: "preview", title: r.message, text: r.message })]),
          h("td", null, [badge(r.label)]),
          h("td", { class: "conf-cell", text: pct(r.confidence) }),
          h("td", { class: "when", text: fmtDate(r.created_at) }),
          h("td", null, [h("button", { class: "link-btn", type: "button", text: "View Details", onclick: function () { openDetails(r); } })])
        ]));
      });
    }).catch(function (e) { toast(e.message, "error"); });
  }

  /* ---------- history ---------- */
  function localBoundary(dateStr, end) {
    if (!dateStr) return "";
    var p = dateStr.split("-"); if (p.length !== 3) return "";
    var d = end ? new Date(+p[0], +p[1] - 1, +p[2], 23, 59, 59) : new Date(+p[0], +p[1] - 1, +p[2], 0, 0, 0);
    return d.toISOString().replace(/\.\d{3}Z$/, "Z");
  }
  var histTimer = null;
  function loadHistory() {
    var q = new URLSearchParams({ page: state.histPage, per_page: perPage(), sort: $("#hSort").value, label: $("#hLabel").value });
    if ($("#hSearch").value.trim()) q.set("q", $("#hSearch").value.trim());
    var f = localBoundary($("#hFrom").value, false), t = localBoundary($("#hTo").value, true);
    if (f) q.set("from", f); if (t) q.set("to", t);
    return api("/api/history?" + q.toString()).then(function (d) {
      state.histPage = d.page;
      var body = $("#histBody"); clear(body);
      if (!d.items.length) body.appendChild(h("tr", null, [h("td", { class: "empty-row", colspan: "6", text: "No predictions match your filters." })]));
      d.items.forEach(function (r, i) {
        var num = d.total - ((d.page - 1) * d.per_page) - i;
        if ($("#hSort").value === "oldest") num = (d.page - 1) * d.per_page + i + 1;
        body.appendChild(h("tr", null, [
          h("td", { class: "when", text: String(num) }),
          h("td", null, [h("div", { class: "preview", title: r.message, text: r.message })]),
          h("td", null, [badge(r.label)]),
          h("td", { class: "conf-cell", text: pct(r.confidence) }),
          h("td", { class: "when", text: fmtDate(r.created_at) }),
          h("td", null, [h("div", { class: "act" }, [
            h("button", { type: "button", title: "View message", "aria-label": "View message", onclick: function () { openDetails(r); } }, [icon("i-eye")]),
            h("button", { class: "del", type: "button", title: "Delete record", "aria-label": "Delete record", onclick: function () { deleteOne(r.id); } }, [icon("i-trash")])
          ])])
        ]));
      });
      var from = d.total ? (d.page - 1) * d.per_page + 1 : 0, to = Math.min(d.total, d.page * d.per_page);
      $("#pagerInfo").textContent = d.total ? "Showing " + from + "-" + to + " of " + d.total : "0 results";
      var pb = $("#pagerBtns"); clear(pb);
      function pbtn(txt, page, dis, on) { var b = h("button", { type: "button", text: txt, onclick: function () { state.histPage = page; loadHistory(); } }); if (dis) b.disabled = true; if (on) b.classList.add("on"); return b; }
      pb.appendChild(pbtn("Prev", d.page - 1, d.page <= 1));
      var lo = Math.max(1, d.page - 2), hi = Math.min(d.pages, lo + 4); lo = Math.max(1, hi - 4);
      for (var p = lo; p <= hi; p++) pb.appendChild(pbtn(String(p), p, false, p === d.page));
      pb.appendChild(pbtn("Next", d.page + 1, d.page >= d.pages));
    }).catch(function (e) { toast(e.message, "error"); });
  }
  function reloadHistoryFirst() { state.histPage = 1; loadHistory(); }
  $("#hSearch").addEventListener("input", function () { clearTimeout(histTimer); histTimer = setTimeout(reloadHistoryFirst, 250); });
  ["hLabel", "hFrom", "hTo", "hSort"].forEach(function (id) { $("#" + id).addEventListener("change", reloadHistoryFirst); });
  $("#hReset").addEventListener("click", function () {
    $("#hSearch").value = ""; $("#hLabel").value = "all"; $("#hFrom").value = ""; $("#hTo").value = ""; $("#hSort").value = "newest"; $("#topSearch").value = ""; reloadHistoryFirst();
  });
  function deleteOne(id) {
    api("/api/history/" + id, { method: "DELETE" }).then(function () { toast("Record deleted."); loadHistory(); loadStats(); })
      .catch(function (e) { toast(e.message, "error"); });
  }
  function clearAll() {
    confirmBox("Clear all history?", "This permanently deletes every saved prediction for this session. This cannot be undone.", "Yes, clear everything", function () {
      api("/api/history", { method: "DELETE" }).then(function (r) {
        toast(r.deleted + " record(s) deleted."); state.histPage = 1; loadStats();
        if (state.current === "history") loadHistory(); if (state.current === "dashboard") loadRecent();
      }).catch(function (e) { toast(e.message, "error"); });
    });
  }
  $("#hClear").addEventListener("click", clearAll);
  $("#setClear").addEventListener("click", clearAll);

  /* top search */
  $("#topSearch").addEventListener("keydown", function (e) {
    if (e.key !== "Enter") return;
    $("#hSearch").value = this.value.trim(); state.histPage = 1;
    if (state.current === "history") loadHistory(); else location.hash = "#/history";
  });

  /* ---------- analytics ---------- */
  function tipFor(container) {
    var tip = h("div", { class: "tip" }); container.appendChild(tip);
    return {
      show: function (target, text) {
        var c = container.getBoundingClientRect(), r = target.getBoundingClientRect();
        tip.textContent = text; tip.style.left = (r.left - c.left + r.width / 2) + "px"; tip.style.top = (r.top - c.top) + "px"; tip.classList.add("show");
      },
      hide: function () { tip.classList.remove("show"); }
    };
  }
  function emptyState(node, text) { clear(node); node.appendChild(h("div", { class: "empty-state", text: text })); }

  function renderDonut(s) {
    var box = $("#aDonut"); clear(box);
    var R = 70, C = 2 * Math.PI * R;
    var wrap = h("div", { class: "donut-wrap chart" });
    var donut = h("div", { class: "donut" });
    var svg = svgEl("svg", { viewBox: "0 0 200 200" });
    svg.appendChild(svgEl("circle", { cx: 100, cy: 100, r: R, stroke: "var(--sage-l)", opacity: ".35" }));
    var tip = tipFor(wrap);
    if (s.total > 0) {
      var spamLen = C * s.spam / s.total, hamLen = C - spamLen;
      var segs = [["Spam", s.spam, "var(--spam)", spamLen, 0], ["Ham", s.ham, "var(--ham)", hamLen, -spamLen]];
      segs.forEach(function (g) {
        if (g[1] === 0) return;
        var c = svgEl("circle", { cx: 100, cy: 100, r: R, stroke: g[2], "stroke-dasharray": g[3] + " " + (C - g[3]), "stroke-dashoffset": g[4], style: "cursor:pointer" });
        c.addEventListener("mouseenter", function () { tip.show(c, g[0] + ": " + g[1] + " (" + (g[1] * 100 / s.total).toFixed(1) + "%)"); });
        c.addEventListener("mouseleave", tip.hide);
        svg.appendChild(c);
      });
    }
    donut.appendChild(svg);
    donut.appendChild(h("div", { class: "center" }, [h("b", { text: s.total ? (s.spam * 100 / s.total).toFixed(1) + "%" : "-" }), h("small", { text: s.total ? "flagged as spam" : "no data yet" })]));
    var legend = h("div", { class: "legend" }, [
      h("div", null, [h("i", { class: "spam" }), "Spam", h("span", { text: s.spam + (s.total ? " (" + (s.spam * 100 / s.total).toFixed(1) + "%)" : "") })]),
      h("div", null, [h("i", { class: "ham" }), "Ham", h("span", { text: s.ham + (s.total ? " (" + (s.ham * 100 / s.total).toFixed(1) + "%)" : "") })])
    ]);
    wrap.appendChild(donut); wrap.appendChild(legend); box.appendChild(wrap);
  }

  function renderConf(s) {
    var box = $("#aConf"); clear(box);
    if (!s.total) { emptyState(box, "Analyse a few messages to see confidence statistics."); return; }
    var bars = h("div", { class: "hbars" });
    [["Spam", s.avg_confidence.spam, "spam"], ["Ham", s.avg_confidence.ham, "ham"]].forEach(function (r) {
      var v = r[1];
      var bar = h("i", { class: r[2] });
      bars.appendChild(h("div", null, [h("div", { class: "lab" }, [r[0], h("span", { text: v == null ? "no messages" : pct(v) })]), h("div", { class: "track" }, [bar])]));
      if (v != null) setTimeout(function () { bar.style.width = v + "%"; }, 60);
    });
    box.appendChild(bars);
  }

  function renderDist(s) {
    var box = $("#aDist"); clear(box);
    if (!s.total) { emptyState(box, "No data yet."); return; }
    var buckets = [0, 0, 0, 0, 0];
    s.events.forEach(function (e) { buckets[Math.min(4, Math.max(0, Math.floor((e.confidence - 50) / 10)))]++; });
    var max = Math.max.apply(null, buckets) || 1, W = 360, H = 130, bw = 40, gap = (W - 5 * bw) / 6;
    var svg = svgEl("svg", { viewBox: "0 0 " + W + " " + H });
    var tip = tipFor(box);
    buckets.forEach(function (n, i) {
      var hh = n / max * 85, x = gap + i * (bw + gap);
      var r = svgEl("rect", { class: "bar", x: x, y: 100 - hh, width: bw, height: Math.max(hh, n ? 3 : 0), rx: 6, fill: "var(--sage)" });
      var lab = (50 + i * 10) + "-" + (60 + i * 10) + "%";
      r.addEventListener("mouseenter", function () { tip.show(r, lab + ": " + n + " message(s)"); });
      r.addEventListener("mouseleave", tip.hide);
      svg.appendChild(r);
      var t = svgEl("text", { x: x + bw / 2, y: 118, "text-anchor": "middle" }); t.textContent = lab; svg.appendChild(t);
      if (n) { var c = svgEl("text", { x: x + bw / 2, y: 96 - hh, "text-anchor": "middle" }); c.textContent = n; svg.appendChild(c); }
    });
    svg.appendChild(svgEl("line", { x1: 0, x2: W, y1: 100, y2: 100 }));
    box.insertBefore(svg, box.firstChild);
  }

  function renderTrend(s) {
    var box = $("#aTrend"); clear(box);
    if (!s.total) { emptyState(box, "No predictions yet. Your daily trend will appear here."); return; }
    var days = [], today = new Date(); today.setHours(0, 0, 0, 0);
    for (var i = 13; i >= 0; i--) { var d = new Date(today); d.setDate(d.getDate() - i); days.push({ d: d, k: dayKey(d), spam: 0, ham: 0 }); }
    var idx = {}; days.forEach(function (x, i) { idx[x.k] = i; });
    s.events.forEach(function (e) { var k = dayKey(new Date(e.t)); if (idx[k] !== undefined) days[idx[k]][e.label === "SPAM" ? "spam" : "ham"]++; });
    var max = Math.max.apply(null, days.map(function (x) { return x.spam + x.ham; })) || 1;
    var W = 700, H = 250, L = 34, B = 28, T = 12, slot = (W - L - 8) / 14, bw = Math.min(30, slot * 0.62), ch = H - B - T;
    var svg = svgEl("svg", { viewBox: "0 0 " + W + " " + H });
    var tip = tipFor(box);
    var steps = Math.min(4, max);
    for (var g = 0; g <= steps; g++) {
      var val = Math.round(max * g / steps), y = T + ch - ch * g / steps;
      svg.appendChild(svgEl("line", { x1: L, x2: W - 4, y1: y, y2: y }));
      var gt = svgEl("text", { x: L - 8, y: y + 3, "text-anchor": "end" }); gt.textContent = val; svg.appendChild(gt);
    }
    days.forEach(function (x, i) {
      var cx = L + i * slot + (slot - bw) / 2, hamH = x.ham / max * ch, spamH = x.spam / max * ch;
      var tt = fmtShortDay(x.d) + ": " + x.spam + " spam, " + x.ham + " ham";
      [[x.ham, hamH, T + ch - hamH, "var(--ham)"], [x.spam, spamH, T + ch - hamH - spamH, "var(--spam)"]].forEach(function (b) {
        if (!b[0]) return;
        var r = svgEl("rect", { class: "bar", x: cx, y: b[2], width: bw, height: b[1], rx: 4, fill: b[3] });
        r.addEventListener("mouseenter", function () { tip.show(r, tt); }); r.addEventListener("mouseleave", tip.hide);
        svg.appendChild(r);
      });
      if (!x.spam && !x.ham) { var hit = svgEl("rect", { class: "bar", x: cx, y: T, width: bw, height: ch, fill: "transparent" }); hit.addEventListener("mouseenter", function () { tip.show(hit, tt); }); hit.addEventListener("mouseleave", tip.hide); svg.appendChild(hit); }
      if (i % 2 === 1 || i === 13) { var lt = svgEl("text", { x: cx + bw / 2, y: H - 8, "text-anchor": "middle" }); lt.textContent = fmtShortDay(x.d); svg.appendChild(lt); }
    });
    box.insertBefore(svg, box.firstChild);
  }

  function renderFeed(s) {
    var box = $("#aFeed"); clear(box);
    if (!s.total) { emptyState(box, "No activity yet."); return; }
    s.events.slice(-6).reverse().forEach(function (e) {
      box.appendChild(h("div", null, [badge(e.label), h("span", { class: "m", text: "Classified with " + pct(e.confidence) + " confidence" }), h("span", { class: "t", text: fmtDate(e.t) })]));
    });
  }

  function renderAnalytics() {
    var s = state.stats; if (!s) return;
    animateNumber($("#aTotal"), s.total); animateNumber($("#aSpam"), s.spam); animateNumber($("#aHam"), s.ham);
    if (s.total) animateNumber($("#aPct"), s.spam * 100 / s.total, 1, "%"); else $("#aPct").textContent = "-";
    renderDonut(s); renderConf(s); renderDist(s); renderTrend(s); renderFeed(s);
  }

  /* ---------- about model ---------- */
  function renderAbout() {
    var m = state.model; if (!m) return;
    var banner = $("#aboutBanner");
    banner.classList.toggle("show", !m.ok); banner.textContent = m.ok ? "" : (m.error || "Model unavailable.");
    var ev = m.evaluation || {}, tk = m.tokenizer || {}, mi = m.model || {};
    $("#vocabUsed").textContent = (tk.vocabulary_used || 0).toLocaleString(); $("#maxLen").textContent = m.max_len;
    var ds = $("#datasetList"); clear(ds);
    [["Source: ", "the public SMS Spam Collection (English SMS messages labelled spam or ham)."],
     ["Tokenizer fitted on: ", (tk.fitted_on_messages || 0).toLocaleString() + " messages with " + (tk.vocabulary_in_tokenizer || 0).toLocaleString() + " distinct words."],
     ["Evaluation set: ", (ev.messages || 0).toLocaleString() + " unique messages (" + (ev.spam || 0).toLocaleString() + " spam, " + (ev.ham || 0).toLocaleString() + " ham)."],
     ["Classes: ", "Spam (1) and Ham (0). Spam is predicted when the output probability is 0.5 or higher."]].forEach(function (r) { ds.appendChild(h("li", null, [h("b", { text: r[0] }), r[1]])); });
    var ar = $("#archList"); clear(ar);
    [["Algorithm: ", "Recurrent neural network (Keras SimpleRNN) for binary text classification."],
     ["Embedding: ", (mi.vocab_size || 0).toLocaleString() + " words x " + (mi.embedding_dim || 0) + " dimensions."],
     ["Recurrent layer: ", mi.rnn_units + " SimpleRNN units (tanh), last state used."],
     ["Output: ", "1 sigmoid unit giving the probability of spam."],
     ["Weights: ", (mi.parameters || 0).toLocaleString() + " trained parameters, run with NumPy (no TensorFlow needed)."],
     ["Confidence: ", "the probability the model assigns to the class it predicted."]].forEach(function (r) { ar.appendChild(h("li", null, [h("b", { text: r[0] }), r[1]])); });
    var grid = $("#metricGrid"); clear(grid);
    [["Accuracy", ev.accuracy], ["Precision", ev.precision], ["Recall", ev.recall], ["F1-score", ev.f1]].forEach(function (r) {
      grid.appendChild(h("div", { class: "metric" }, [h("b", { text: r[1] != null ? r[1].toFixed(2) + "%" : "-" }), h("small", { text: r[0] })]));
    });
    var cmx = ev.confusion || {}, cm = $("#cmGrid"); clear(cm);
    [["", "h"], ["Pred. Ham", "h"], ["Pred. Spam", "h"], ["Actual Ham", "h"], [cmx.tn, "g"], [cmx.fp, "r"], ["Actual Spam", "h"], [cmx.fn, "r"], [cmx.tp, "g"]].forEach(function (c) {
      cm.appendChild(h("div", { class: c[1], text: c[0] == null ? "-" : String(c[0]).replace(/\B(?=(\d{3})+(?!\d))/g, ",") }));
    });
    $("#evalSub").textContent = "Real results from running this model on " + (ev.messages || 0).toLocaleString() + " unique messages of the public SMS Spam Collection at threshold 0.5.";
    $("#evalCaveat").textContent = "These messages overlap with the data the model was trained on, so the scores describe fit on the public dataset rather than a held-out test. Metrics for brand-new messages may be lower.";
  }

  /* ---------- model status / health ---------- */
  function loadModel() {
    return api("/api/model").then(function (m) {
      state.model = m;
      $("#statusDot").classList.toggle("bad", !m.ok);
      $("#statusText").textContent = m.ok ? "Model online" : "Model unavailable";
      $("#statusSub").textContent = m.ok ? "RNN - " + (m.model.parameters || 0).toLocaleString() + " parameters" : "Check deployment files";
      var b = $("#modelBanner"); b.classList.toggle("show", !m.ok); b.textContent = m.ok ? "" : (m.error || "The model could not be loaded.");
      if (m.evaluation && m.evaluation.accuracy != null) { var a = $('[data-count="acc"]'); animateNumber(a, m.evaluation.accuracy, 2, "%"); }
      addNote(m.ok ? "ok" : "spam", m.ok ? "Model ready" : "Model unavailable", m.ok ? "The spam classifier is loaded and ready." : (m.error || "Model failed to load."));
      if (state.current === "about") renderAbout();
    }).catch(function () {
      $("#statusText").textContent = "Server unreachable"; $("#statusDot").classList.add("bad");
    });
  }

  /* ---------- logout ---------- */
  function doLogout() {
    confirmBox("Log out?", "Logging out ends this browser session and erases the prediction history saved for it. Continue?", "Log out", function () {
      api("/api/logout", { method: "POST" }).then(function () {
        store("spamshield-name", ""); state.notes = [];
        toast("You have been logged out. Starting a fresh session...");
        setTimeout(function () { location.hash = "#/dashboard"; location.reload(); }, 900);
      }).catch(function (e) { toast(e.message, "error"); });
    });
  }

  /* ---------- router ---------- */
  var PAGES = ["dashboard", "detect", "history", "analytics", "about", "settings"];
  function show(name) {
    state.current = name;
    $$(".page").forEach(function (p) { p.classList.toggle("active", p.id === "page-" + name); });
    $$("#nav a[data-page]").forEach(function (a) { a.classList.toggle("active", a.getAttribute("data-page") === name); });
    closeMenu(); window.scrollTo({ top: 0 });
    if (name === "dashboard") { loadStats(); loadRecent(); }
    if (name === "history") loadHistory();
    if (name === "analytics") loadStats().then(renderAnalytics);
    if (name === "about") renderAbout();
    if (name === "settings") { applyName(); $("#setPer").value = String(perPage()); }
  }
  function route() {
    var name = location.hash.replace(/^#\/?/, "");
    if (name === "logout") { history.replaceState(null, "", "#/" + state.current); doLogout(); return; }
    if (PAGES.indexOf(name) < 0) name = "dashboard";
    show(name);
  }
  window.addEventListener("hashchange", route);

  /* ---------- init ---------- */
  setTheme(document.documentElement.getAttribute("data-theme"));
  setMotion(document.documentElement.classList.contains("reduce-motion"));
  applyName(); renderNotes();
  loadModel().then(route);
  route();
})();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
