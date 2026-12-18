"""
Configuration, authentication, logging, and database for aicore-proxy.

Loads settings from env vars and /etc/aicore-proxy/config.json (hot-reloaded).
Manages API key validation and SQLite usage logging.
"""

import os
import sys
import json
import time
import hashlib
import logging
import sqlite3
import secrets
import threading
from collections import OrderedDict


# ---------------------------------------------------------------------------
# Logging — one logger for the whole app, timestamped, level-aware.
# Level: LOG_LEVEL env (DEBUG/INFO/WARNING/...), defaults to INFO
# (DEBUG when VERBOSE is on — set further below once config is loaded).
# ---------------------------------------------------------------------------
logger = logging.getLogger("aicore-proxy")
if not logger.handlers:
    _handler = logging.StreamHandler(sys.stdout)
    _handler.setFormatter(logging.Formatter(
        "%(asctime)s %(levelname)s [proxy] %(message)s", "%Y-%m-%d %H:%M:%S%z"))
    logger.addHandler(_handler)
    logger.propagate = False
logger.setLevel(logging.INFO)


# ---------------------------------------------------------------------------
# Config file loading — /etc/aicore-proxy/config.json (optional, volume-mounted)
# Priority: env var > config file. Config file api_keys hot-reloaded every 60s.
# ---------------------------------------------------------------------------
_CONFIG_PATH = os.environ.get("CONFIG_PATH", "/etc/aicore-proxy/config.json")
_config_file_data = {}
_config_file_mtime = 0
_config_file_lock = threading.Lock()
_config_last_check = 0


def _load_config_file():
    """Load config from JSON file if it exists. Returns cached data if file unchanged."""
    global _config_file_data, _config_file_mtime, _config_last_check
    now = time.time()
    with _config_file_lock:
        if now - _config_last_check < 60:
            return _config_file_data
        _config_last_check = now
    try:
        mtime = os.path.getmtime(_CONFIG_PATH)
        with _config_file_lock:
            if mtime == _config_file_mtime:
                return _config_file_data
        with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError("config file must contain a JSON object")
        with _config_file_lock:
            _config_file_data = data
            _config_file_mtime = mtime
        logger.info("Config file loaded/reloaded: %s", _CONFIG_PATH)
        return data
    except FileNotFoundError:
        return {}
    except Exception as e:
        logger.error("Config file error (keeping previous config): %s", e)
        with _config_file_lock:
            return _config_file_data


def _cfg(env_key, config_key=None, default=None):
    """Get config value: env var takes priority, then config file, then default."""
    val = os.environ.get(env_key)
    if val is not None:
        return val
    if config_key is None:
        config_key = env_key.lower()
    cfg = _load_config_file()
    return cfg.get(config_key, default)


def _cfg_bool(env_key, config_key=None, default=False):
    return str(_cfg(env_key, config_key, default)).strip().lower() in ("true", "1", "yes", "on")


def _cfg_int(env_key, config_key=None, default=0, minimum=None):
    try:
        val = int(_cfg(env_key, config_key, default))
    except (TypeError, ValueError):
        val = default
    if minimum is not None:
        val = max(minimum, val)
    return val


# ---------------------------------------------------------------------------
# Configuration — env vars take priority, then config file, then defaults
# ---------------------------------------------------------------------------
# Load config file once at startup for non-hot-reloaded fields
_startup_config = _load_config_file()

CLIENT_ID = _cfg("SAP_CLIENT_ID", "sap_client_id")
CLIENT_SECRET = _cfg("SAP_CLIENT_SECRET", "sap_client_secret")
AUTH_URL = _cfg("SAP_AUTH_URL", "sap_auth_url")
AI_API_URL = _cfg("SAP_AI_API_URL", "sap_ai_api_url")


def _parse_dep_list(val):
    """Normalize a deployment-id setting into a list of trimmed strings.

    Accepts a list of strings, a comma-separated string, or any scalar coerced
    to string. Returns [] for None / empty inputs.
    """
    if val is None:
        return []
    if isinstance(val, list):
        return [d.strip() for d in val if isinstance(d, str) and d.strip()]
    return [d.strip() for d in str(val).split(",") if d.strip()]


# ---------------------------------------------------------------------------
# Deployment IDs — two modes:
#
# 1. Flat (legacy):       SAP_DEPLOYMENT_ID="id1,id2"  /  "sap_deployment_id": ["id1","id2"]
#    All requests are load-balanced across the same pool, ignoring the client's
#    "model" field.
#
# 2. Model-aware (opt-in): per-model env vars OR a dict in the config file:
#       SAP_DEPLOYMENT_ID_OPUS="id1,id2"
#       SAP_DEPLOYMENT_ID_SONNET="id3"
#       SAP_DEPLOYMENT_ID_HAIKU="id4"
#       "sap_deployment_id": {"opus": ["id1","id2"], "sonnet": "id3", "haiku": "id4"}
#    The proxy inspects the request's "model" string for "opus"/"sonnet"/"haiku"
#    and routes to the matching pool. If no keyword matches (or that pool is
#    empty) it falls back to the union of all configured deployments.
#
# DEPLOYMENT_IDS is always the union (used for active-count bookkeeping and the
# fallback pool). DEPLOYMENT_IDS_BY_MODEL is non-empty only in mode 2.
# ---------------------------------------------------------------------------
MODEL_KEYWORDS = ("opus", "sonnet", "haiku")

DEPLOYMENT_IDS_BY_MODEL = {}

# Per-model env vars (highest priority) — if any is set, model-aware mode kicks in.
for _kw in MODEL_KEYWORDS:
    _env = os.environ.get(f"SAP_DEPLOYMENT_ID_{_kw.upper()}")
    if _env:
        DEPLOYMENT_IDS_BY_MODEL[_kw] = _parse_dep_list(_env)

_dep_raw = _cfg("SAP_DEPLOYMENT_ID", "sap_deployment_id", "")
if isinstance(_dep_raw, dict):
    # Config file specifies per-model dict; env vars (above) override matching keys.
    for _k, _v in _dep_raw.items():
        _kk = _k.lower()
        if _kk in MODEL_KEYWORDS and _kk not in DEPLOYMENT_IDS_BY_MODEL:
            DEPLOYMENT_IDS_BY_MODEL[_kk] = _parse_dep_list(_v)
    DEPLOYMENT_IDS = sorted({d for lst in DEPLOYMENT_IDS_BY_MODEL.values() for d in lst})
elif DEPLOYMENT_IDS_BY_MODEL:
    # Only per-model env vars supplied; no legacy list to merge.
    DEPLOYMENT_IDS = sorted({d for lst in DEPLOYMENT_IDS_BY_MODEL.values() for d in lst})
else:
    DEPLOYMENT_IDS = _parse_dep_list(_dep_raw)

RESOURCE_GROUP = _cfg("SAP_RESOURCE_GROUP", "sap_resource_group", "default")
VERBOSE = _cfg_bool("VERBOSE", "verbose", False)
ENABLE_STATS = _cfg_bool("ENABLE_STATS", "enable_stats", False)
# Client-side pacing: SAP AI Core / Bedrock batches multiple tokens into each
# content_block_delta (typically 3-6 chars per delta, ~30-70 ms apart), which
# makes replies visually appear in chunks rather than streaming. When enabled,
# text_delta events are split into smaller pieces before forwarding so the
# stream reads more like the direct-Anthropic-API experience. Only text_delta
# is split; input_json_delta (tool calls) and non-text events pass through
# untouched. Token counts and usage stats are unaffected.
SMOOTH_STREAM = _cfg_bool("SMOOTH_STREAM", "smooth_stream", False)
# Chars per re-emitted delta. Smaller => more events, more typewriter-like.
SMOOTH_STREAM_CHARS = _cfg_int("SMOOTH_STREAM_CHARS", "smooth_stream_chars", 2, minimum=1)
# Delay between re-emitted deltas, in milliseconds. 0 = split without pacing.
SMOOTH_STREAM_DELAY_MS = _cfg_int("SMOOTH_STREAM_DELAY_MS", "smooth_stream_delay_ms", 15, minimum=0)
# Streaming keep-alive: if upstream is silent for this many seconds, emit an
# SSE keep-alive (`: keepalive` comment before message_start, `event: ping`
# after) so clients, Cloudflare and corporate proxies don't treat the stream as
# idle. 0 disables. The real Anthropic API sends ping events the same way.
SSE_PING_INTERVAL = _cfg_int("SSE_PING_INTERVAL", "sse_ping_interval", 10, minimum=0)
# Optional bytes of SSE comment padding sent first in every stream. Some
# buffering middleboxes (corporate HTTPS inspection, AV web shields — common
# on Windows work laptops) hold the response until a few KB have arrived;
# 2048-4096 usually forces them to start forwarding. 0 = off.
SSE_INITIAL_PADDING = _cfg_int("SSE_INITIAL_PADDING", "sse_initial_padding", 0, minimum=0)
# Request body cap (MB). Anthropic's own Messages API limit is 32 MB.
MAX_REQUEST_BODY_MB = _cfg_int("MAX_REQUEST_BODY_MB", "max_request_body_mb", 32, minimum=1)
# Admin API token — required to hit /admin/*. If unset, admin routes return 403.
ADMIN_TOKEN = str(_cfg("ADMIN_TOKEN", "admin_token", "") or "")
# Fail closed: when true, requests are rejected if no API keys are configured
# (instead of the backward-compatible "no keys = open proxy" behaviour).
REQUIRE_AUTH = _cfg_bool("REQUIRE_AUTH", "require_auth", False)
# Brute-force protection: max failed auth attempts per client IP per window.
AUTH_FAIL_LIMIT = _cfg_int("AUTH_FAIL_LIMIT", "auth_fail_limit", 20, minimum=0)
AUTH_FAIL_WINDOW = _cfg_int("AUTH_FAIL_WINDOW", "auth_fail_window", 60, minimum=1)
# Usage-log retention in days (0 = keep forever). Pruned hourly.
STATS_RETENTION_DAYS = _cfg_int("STATS_RETENTION_DAYS", "stats_retention_days", 0, minimum=0)

_level_name = str(_cfg("LOG_LEVEL", "log_level", "DEBUG" if VERBOSE else "INFO")).upper()
logger.setLevel(getattr(logging, _level_name, logging.INFO))

if not CLIENT_ID or not CLIENT_SECRET or not AUTH_URL or not AI_API_URL:
    raise ValueError("SAP credentials required: set SAP_CLIENT_ID, SAP_CLIENT_SECRET, SAP_AUTH_URL, SAP_AI_API_URL via env vars or config file")
if not DEPLOYMENT_IDS:
    raise ValueError("SAP_DEPLOYMENT_ID must contain at least one deployment ID")

if DEPLOYMENT_IDS_BY_MODEL:
    logger.info("Configured %d deployment(s) in model-aware mode: %s",
                len(DEPLOYMENT_IDS), dict(DEPLOYMENT_IDS_BY_MODEL))
else:
    logger.info("Configured %d deployment(s): %s", len(DEPLOYMENT_IDS), DEPLOYMENT_IDS)


# ---------------------------------------------------------------------------
# Blocking-work offload
#
# Under gunicorn's gevent worker everything runs on ONE OS thread; a CPU-heavy
# call (PBKDF2 = ~90 ms) freezes every in-flight stream. Run such work on
# gevent's native threadpool when monkey-patched (hashlib releases the GIL), or
# inline otherwise (tests, `python app.py`).
# ---------------------------------------------------------------------------
def run_blocking(fn, *args):
    try:
        from gevent import monkey
        if monkey.is_module_patched("threading"):
            import gevent
            return gevent.get_hub().threadpool.apply(fn, args)
    except ImportError:
        pass
    return fn(*args)


# ---------------------------------------------------------------------------
# API Key Authentication
#
# Keys are never stored in plaintext. Two digests per key:
#   key_hash — PBKDF2-HMAC-SHA256 (600k iters). Stable row identifier used by
#              the admin API and usage_log; computed rarely (key creation,
#              admin lookups, one-time legacy backfill).
#   key_fast — PBKDF2-HMAC-SHA512, 1024 iters (~0.7 ms). Lookup digest for
#              keys the process hasn't seen yet. Server-generated keys carry
#              256 bits of entropy and admin-supplied keys must be >= 32 chars,
#              so a 600k-iteration KDF adds no meaningful protection for them
#              while turning every unauthenticated request into a
#              CPU-exhaustion vector (~90 ms each on the single gevent worker).
#
# Per request, in order:
#   1. in-memory cache of keys already verified by this process (dict lookup,
#      invalidated whenever the key set is rebuilt) — the normal path;
#   2. key_fast digest, computed on a native thread (off the event loop);
#   3. legacy rows without key_fast: 600k PBKDF2, max 2 concurrent, then
#      key_fast is back-filled.
# Client IPs over the failed-auth limit only get step 1, so a flood of bogus
# keys costs no hashing at all once it is throttled.
#
# DB rows created before key_fast existed are "legacy": a request whose fast
# digest misses is checked against them with PBKDF2 (offloaded to a native
# thread, max 2 concurrently); on a hit key_fast is back-filled so the slow
# path disappears after each legacy key's first use. Once no legacy rows
# remain, an unknown key is rejected without any PBKDF2 at all.
#
# Sources (merged): API_KEYS env var, config file api_keys, SQLite DB.
# No keys configured → auth disabled (unless REQUIRE_AUTH=true).
# If the DB source can't be read, the previous key set is kept; if it has
# never been read successfully, auth fails CLOSED (all requests rejected).
# ---------------------------------------------------------------------------
_FAST_KEY = b"aicore-proxy/api-key/lookup-v3"
_FAST_ITERS = 1024
_PBKDF2_SALT = b"aicore-proxy/api-key"
_PBKDF2_ITERS = 600_000

_api_keys_lock = threading.Lock()
_api_keys_last_refresh = 0
_fast_index = {}            # key_fast -> identity dict
_legacy_index = {}          # key_hash -> identity dict (DB rows without key_fast)
_db_keys_ok = None          # None = never loaded, True = last load OK, False = last load failed
_db_index_cache = ({}, {})  # last good (fast, legacy) from DB
_api_key_hashes = set()     # all active key_hash values (introspection/tests)
_pbkdf2_memo = OrderedDict()  # raw key -> key_hash, bounded LRU
_PBKDF2_MEMO_MAX = 512
_verified = OrderedDict()     # raw key -> identity, keys verified by this process (LRU)
_VERIFIED_MAX = 1024
_slow_verify_sem = threading.BoundedSemaphore(2)
# Short (possibly human-chosen) legacy DB keys are never given a persisted
# fast digest — they stay on the PBKDF2 path so a DB leak can't be
# brute-forced cheaply. Server-generated keys are ~46 chars.
MIN_FAST_KEY_LEN = 32


def fast_key_digest(key):
    """Lookup digest (PBKDF2-HMAC-SHA512, 1024 iterations) for high-entropy API keys.

    Deliberately light: see the section comment above. Short keys never get
    this digest persisted. '' for empty input.
    """
    if not key:
        return ""
    return hashlib.pbkdf2_hmac("sha512", key.encode("utf-8"), _FAST_KEY,
                               _FAST_ITERS, dklen=64).hex()


def _remember(cache, key, value, limit):
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > limit:
        cache.popitem(last=False)


def _pbkdf2(key):
    return hashlib.pbkdf2_hmac("sha256", key.encode("utf-8"), _PBKDF2_SALT,
                               _PBKDF2_ITERS, dklen=32).hex()


def hash_key(key):
    """Return the deterministic PBKDF2-HMAC-SHA256 hex digest of an API key.

    This is the stable identifier stored in api_keys.key_hash / usage_log.
    Memoized per key (bounded LRU) and offloaded off the event loop.
    Empty/None → ''.
    """
    if not key:
        return ""
    with _api_keys_lock:
        kh = _pbkdf2_memo.get(key)
        if kh:
            _pbkdf2_memo.move_to_end(key)
            return kh
    kh = run_blocking(_pbkdf2, key)
    with _api_keys_lock:
        _remember(_pbkdf2_memo, key, kh, _PBKDF2_MEMO_MAX)
    return kh


def key_prefix(key):
    """Return a masked prefix suitable for display: first 12 chars + '…'.

    Never reveals more than a third of the key, so short keys aren't shown
    (or logged) in full.
    """
    if not key:
        return ""
    n = min(12, len(key) // 3)
    return key[:n] + "…"


def _identity(key_hash, prefix, name, source):
    return {"key_hash": key_hash, "key_prefix": prefix or "", "name": name or "", "source": source}


def _load_db_keys():
    """Return (fast_index, legacy_index) from the DB. Raises on DB errors."""
    fast, legacy = {}, {}
    with _db_lock:
        rows = _db.execute(
            "SELECT key_hash, key_prefix, name, key_fast FROM api_keys WHERE enabled = 1"
        ).fetchall()
    for kh, kp, name, kf in rows:
        if not kh:
            continue
        ident = _identity(kh, kp, name, "db")
        if kf:
            fast[kf] = ident
        else:
            legacy[kh] = ident
    return fast, legacy


def _refresh_api_keys(force=False):
    """Refresh the merged key index from all sources (at most every 60s)."""
    global _api_keys_last_refresh, _fast_index, _legacy_index, _api_key_hashes
    global _db_keys_ok, _db_index_cache
    now = time.time()
    with _api_keys_lock:
        if not force and now - _api_keys_last_refresh < 60:
            return
        _api_keys_last_refresh = now

    fast, legacy = {}, {}
    plain = []
    # Source 1: env var
    for k in os.environ.get("API_KEYS", "").split(","):
        if k.strip():
            plain.append((k.strip(), "env"))
    # Source 2: config file (hot-reloaded)
    cfg_keys = _load_config_file().get("api_keys", [])
    if isinstance(cfg_keys, list):
        for k in cfg_keys:
            if isinstance(k, str) and k.strip():
                plain.append((k.strip(), "config"))
    for k, src in plain:
        fast[run_blocking(fast_key_digest, k)] = _identity(hash_key(k), key_prefix(k), src, src)

    # Source 3: SQLite DB
    if ENABLE_STATS and _db:
        try:
            db_fast, db_legacy = _load_db_keys()
            with _api_keys_lock:
                _db_index_cache = (db_fast, db_legacy)
            if _db_keys_ok is False:
                logger.info("API key DB readable again")
            _db_keys_ok = True
        except Exception as e:
            logger.error("Failed to load API keys from DB (%s); %s", e,
                         "keeping previous key set" if _db_keys_ok is not None
                         else "failing closed until it succeeds")
            # A never-loaded DB stays None → _db_failed_closed() rejects everything.
            if _db_keys_ok is not None:
                _db_keys_ok = False
            # Retry soon rather than in 60s.
            with _api_keys_lock:
                _api_keys_last_refresh = now - 50
        with _api_keys_lock:
            db_fast, db_legacy = _db_index_cache
        fast.update(db_fast)
        legacy.update(db_legacy)

    with _api_keys_lock:
        _fast_index = fast
        _legacy_index = legacy
        _api_key_hashes = {i["key_hash"] for i in fast.values()} | set(legacy)
        # Drop cached verifications for keys that were deleted/disabled, and
        # refresh the identity (name may have changed) for the rest.
        by_hash = {i["key_hash"]: i for i in fast.values()}
        by_hash.update(legacy)
        for k in list(_verified):
            ident = by_hash.get(_verified[k]["key_hash"])
            if ident is None:
                del _verified[k]
            else:
                _verified[k] = ident


def _db_failed_closed():
    """True if the DB is a key source but has never been read successfully."""
    return bool(ENABLE_STATS and _db is not None and _db_keys_ok is None)


def auth_enabled():
    """True if client authentication is enforced."""
    _refresh_api_keys()
    if REQUIRE_AUTH or _db_failed_closed():
        return True
    with _api_keys_lock:
        return bool(_fast_index or _legacy_index)


def _backfill_key_fast(key_hash, fd):
    if not (ENABLE_STATS and _db):
        return
    try:
        db_execute_write("UPDATE api_keys SET key_fast = ? WHERE key_hash = ? AND key_fast IS NULL",
                         (fd, key_hash))
        logger.info("Back-filled fast lookup digest for key %s…", key_hash[:12])
    except Exception as e:
        logger.warning("key_fast back-fill failed: %s", e)


def authenticate_api_key(key, allow_hashing=True):
    """Return the identity dict for a valid key, else None.

    allow_hashing=False only consults keys this process has already verified
    (no KDF work at all) — used for callers that are already rate-limited.
    """
    if not key or not isinstance(key, str) or len(key) > 512:
        return None
    _refresh_api_keys()
    with _api_keys_lock:
        ident = _verified.get(key)
        if ident:
            _verified.move_to_end(key)
            return ident
        if not (_fast_index or _legacy_index):
            return None
    if not allow_hashing:
        return None
    fd = run_blocking(fast_key_digest, key)
    with _api_keys_lock:
        ident = _fast_index.get(fd)
        has_legacy = bool(_legacy_index)
    if ident is None and has_legacy:
        ident = _verify_legacy(key, fd)
    if ident:
        with _api_keys_lock:
            _remember(_verified, key, ident, _VERIFIED_MAX)
    return ident


def _verify_legacy(key, fd):
    """Slow path: DB rows without key_fast (created before v3)."""
    # Bounded concurrency so a flood of bogus keys can only ever occupy two
    # native threads.
    if not _slow_verify_sem.acquire(timeout=0.5):
        logger.warning("Legacy key verification busy; rejecting request")
        return None
    try:
        kh = run_blocking(_pbkdf2, key)
    finally:
        _slow_verify_sem.release()
    persist = len(key) >= MIN_FAST_KEY_LEN
    with _api_keys_lock:
        ident = _legacy_index.get(kh)
        if ident:
            _remember(_pbkdf2_memo, key, kh, _PBKDF2_MEMO_MAX)
            if persist:
                _legacy_index.pop(kh, None)
                _fast_index[fd] = ident
    # Short keys are only cached in memory (_verified); they never get a
    # stored fast digest, so a DB leak can't be brute-forced cheaply.
    if ident and persist:
        _backfill_key_fast(kh, fd)
    return ident


def validate_api_key(key):
    """Bool wrapper around authenticate_api_key()."""
    return authenticate_api_key(key) is not None


def reset_api_keys_cache():
    """Force refresh of API keys cache on next check."""
    global _api_keys_last_refresh
    with _api_keys_lock:
        _api_keys_last_refresh = 0


def admin_token_configured():
    """True iff ADMIN_TOKEN is set to a non-empty value."""
    return bool(ADMIN_TOKEN)


def validate_admin_token(token):
    """Constant-time comparison against ADMIN_TOKEN. False if unconfigured."""
    if not ADMIN_TOKEN or not token:
        return False
    return secrets.compare_digest(str(token).encode("utf-8"), ADMIN_TOKEN.encode("utf-8"))


_ANON_IDENTITY = None


def usage_identity(key_or_identity):
    """Resolve what to record in usage_log for a request.

    Accepts an identity dict (from authenticate_api_key), a raw key string
    (auth disabled — hashed once and memoized), or ''/None (anonymous).
    """
    global _ANON_IDENTITY
    if isinstance(key_or_identity, dict):
        return key_or_identity
    if key_or_identity:
        ident = authenticate_api_key(key_or_identity) if auth_enabled() else None
        if ident:
            return ident
        return _identity(hash_key(key_or_identity), key_prefix(key_or_identity), "", "unverified")
    if _ANON_IDENTITY is None:
        _ANON_IDENTITY = _identity(hash_key("anonymous"), "anonymous", "", "anonymous")
    return _ANON_IDENTITY


# ---------------------------------------------------------------------------
# SQLite Usage Tracking (opt-in via ENABLE_STATS=true)
#
# Schema (v3 — no plaintext keys):
#   api_keys(key_hash PK, key_prefix, name, created_at, enabled, key_fast)
#   usage_log(id PK, key_hash, key_prefix, timestamp, deployment_id,
#             input_tokens, output_tokens, status_code, stream, duration_ms,
#             model, endpoint, stop_reason, error_type, client_ip,
#             user_agent, request_id)
#
# `timestamp` is UTC (SQLite CURRENT_TIMESTAMP); the admin API converts to the
# container's local time zone for day grouping.
#
# status_code semantics for streams: 200 = completed (message_stop seen);
# 499 = client disconnected before completion; 502 = upstream stream broke /
# ended without message_stop; upstream `event: error` maps to 429/500/529 by
# error type. `error_type` carries the detail.
#
# v1 schemas (plaintext key columns) are migrated in place: each row is
# rehashed and the plaintext column dropped.
# ---------------------------------------------------------------------------
_db = None
_db_lock = threading.RLock()

_USAGE_LOG_V3_COLUMNS = {
    "model": "TEXT",
    "endpoint": "TEXT",
    "stop_reason": "TEXT",
    "error_type": "TEXT",
    "client_ip": "TEXT",
    "user_agent": "TEXT",
    "request_id": "TEXT",
}


def _column_names(conn, table):
    return [r[1] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()]


def _ensure_columns(conn, table, columns):
    existing = set(_column_names(conn, table))
    for col, ctype in columns.items():
        if col not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {ctype}")


def _migrate_api_keys_v1_to_v2(conn):
    """If api_keys still has a plaintext `key` column, rehash and drop it."""
    cols = _column_names(conn, "api_keys")
    if "key_hash" in cols and "key" not in cols:
        return  # already migrated

    if "key" in cols and "key_hash" not in cols:
        logger.info("Migrating api_keys: hashing plaintext keys → key_hash")
        conn.execute("ALTER TABLE api_keys ADD COLUMN key_hash TEXT")
        conn.execute("ALTER TABLE api_keys ADD COLUMN key_prefix TEXT")
        conn.execute("ALTER TABLE api_keys ADD COLUMN key_fast TEXT")
        rows = conn.execute("SELECT rowid, key FROM api_keys").fetchall()
        for rowid, raw in rows:
            if not raw:
                continue
            conn.execute(
                "UPDATE api_keys SET key_hash = ?, key_prefix = ?, key_fast = ? WHERE rowid = ?",
                (_pbkdf2(raw), key_prefix(raw), fast_key_digest(raw), rowid),
            )
        # Rebuild the table without the plaintext `key` column and with key_hash as PK.
        conn.execute("""CREATE TABLE api_keys_new (
            key_hash TEXT PRIMARY KEY,
            key_prefix TEXT,
            name TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            enabled BOOLEAN DEFAULT 1,
            key_fast TEXT
        )""")
        conn.execute(
            "INSERT OR IGNORE INTO api_keys_new (key_hash, key_prefix, name, created_at, enabled, key_fast) "
            "SELECT key_hash, key_prefix, name, created_at, enabled, key_fast FROM api_keys "
            "WHERE key_hash IS NOT NULL AND key_hash != ''"
        )
        conn.execute("DROP TABLE api_keys")
        conn.execute("ALTER TABLE api_keys_new RENAME TO api_keys")
        conn.commit()
        # Reclaim the pages that used to hold plaintext keys.
        try:
            conn.execute("VACUUM")
        except sqlite3.OperationalError:
            pass
        logger.info("Migration complete: plaintext keys removed from DB")


def _migrate_usage_log_v1_to_v2(conn):
    """Replace plaintext api_key with key_hash + key_prefix (best-effort backfill)."""
    cols = _column_names(conn, "usage_log")
    if "key_hash" in cols and "api_key" not in cols:
        return

    if "api_key" in cols and "key_hash" not in cols:
        logger.info("Migrating usage_log: hashing api_key → key_hash + key_prefix")
        conn.execute("ALTER TABLE usage_log ADD COLUMN key_hash TEXT")
        conn.execute("ALTER TABLE usage_log ADD COLUMN key_prefix TEXT")
        rows = conn.execute(
            "SELECT rowid, api_key FROM usage_log WHERE key_hash IS NULL"
        ).fetchall()
        memo = {}
        for rowid, raw in rows:
            raw = raw or ""
            if raw not in memo:
                memo[raw] = _pbkdf2(raw) if raw else ""
            conn.execute(
                "UPDATE usage_log SET key_hash = ?, key_prefix = ? WHERE rowid = ?",
                (memo[raw], key_prefix(raw), rowid),
            )
        # Rebuild without the plaintext api_key column.
        conn.execute("""CREATE TABLE usage_log_new (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            key_hash TEXT NOT NULL,
            key_prefix TEXT,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            deployment_id TEXT,
            input_tokens INTEGER DEFAULT 0,
            output_tokens INTEGER DEFAULT 0,
            status_code INTEGER,
            stream BOOLEAN,
            duration_ms INTEGER
        )""")
        conn.execute(
            "INSERT INTO usage_log_new (id, key_hash, key_prefix, timestamp, deployment_id, "
            "input_tokens, output_tokens, status_code, stream, duration_ms) "
            "SELECT id, key_hash, key_prefix, timestamp, deployment_id, "
            "input_tokens, output_tokens, status_code, stream, duration_ms FROM usage_log"
        )
        conn.execute("DROP TABLE usage_log")
        conn.execute("ALTER TABLE usage_log_new RENAME TO usage_log")
        conn.commit()
        try:
            conn.execute("VACUUM")
        except sqlite3.OperationalError:
            pass
        logger.info("Migration complete: usage_log rehashed")


def init_db(path):
    """Open (creating/migrating as needed) the stats DB. Returns the connection."""
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False, timeout=10)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    # Fresh installs get the v3 schema directly. Older DBs get migrated below.
    conn.execute("""CREATE TABLE IF NOT EXISTS api_keys (
        key_hash TEXT PRIMARY KEY,
        key_prefix TEXT,
        name TEXT NOT NULL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        enabled BOOLEAN DEFAULT 1,
        key_fast TEXT
    )""")
    conn.execute("""CREATE TABLE IF NOT EXISTS usage_log (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        key_hash TEXT NOT NULL,
        key_prefix TEXT,
        timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        deployment_id TEXT,
        input_tokens INTEGER DEFAULT 0,
        output_tokens INTEGER DEFAULT 0,
        status_code INTEGER,
        stream BOOLEAN,
        duration_ms INTEGER
    )""")
    _migrate_api_keys_v1_to_v2(conn)
    _migrate_usage_log_v1_to_v2(conn)
    # v2 → v3: additive columns only.
    _ensure_columns(conn, "api_keys", {"key_fast": "TEXT"})
    _ensure_columns(conn, "usage_log", _USAGE_LOG_V3_COLUMNS)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_usage_key_ts ON usage_log(key_hash, timestamp)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_usage_ts ON usage_log(timestamp)")
    conn.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_api_keys_fast ON api_keys(key_fast)")
    conn.commit()
    return conn


if ENABLE_STATS:
    _db_path = os.environ.get("DB_PATH", "/etc/aicore-proxy/proxy.db")
    _db = init_db(_db_path)
    logger.info("Stats enabled, SQLite DB: %s", _db_path)
    if not ADMIN_TOKEN:
        logger.warning("ENABLE_STATS is on but ADMIN_TOKEN is unset — /admin/* endpoints will refuse all requests.")


_last_prune = 0


def _maybe_prune():
    """Delete usage rows older than STATS_RETENTION_DAYS (at most hourly)."""
    global _last_prune
    if not STATS_RETENTION_DAYS:
        return
    now = time.time()
    if now - _last_prune < 3600:
        return
    _last_prune = now
    try:
        cur = _db.execute("DELETE FROM usage_log WHERE timestamp < datetime('now', ?)",
                          (f"-{STATS_RETENTION_DAYS} days",))
        if cur.rowcount:
            logger.info("Pruned %d usage_log rows older than %d days", cur.rowcount, STATS_RETENTION_DAYS)
    except Exception as e:
        logger.warning("usage_log prune failed: %s", e)


def _log_key_label(ident):
    """Key label for the access log: name and a short hash id, never key characters."""
    kh = ident.get("key_hash") or ""
    name = ident.get("name") or ""
    if not kh:
        return ident.get("source") or "-"
    return f"{name}#{kh[:8]}" if name else f"#{kh[:8]}"


def log_usage(api_key, deployment_id, input_tokens, output_tokens, status_code, stream, duration_ms,
              **extra):
    """Record one finished request: an access-log line always, a usage_log row if stats are on.

    `api_key` may be an identity dict (preferred), a raw key, or ''/None.
    `extra` (all optional): model, endpoint, stop_reason, error_type,
    client_ip, user_agent, request_id.
    """
    try:
        ident = usage_identity(api_key)
    except Exception as e:  # never let bookkeeping break a request
        logger.warning("usage identity resolution failed: %s", e)
        ident = _identity("", "", "", "error")
    fields = {k: extra.get(k) for k in _USAGE_LOG_V3_COLUMNS}
    logger.info(
        "req=%s %s model=%s stream=%s status=%s%s dep=%s in=%s out=%s dur=%sms key=%s ip=%s%s",
        fields["request_id"] or "-", fields["endpoint"] or "-", fields["model"] or "-",
        bool(stream), status_code,
        f" error={fields['error_type']}" if fields["error_type"] else "",
        deployment_id or "-", input_tokens, output_tokens, duration_ms,
        _log_key_label(ident), fields["client_ip"] or "-",
        f" stop={fields['stop_reason']}" if fields["stop_reason"] else "",
    )
    if not ENABLE_STATS or not _db:
        return
    ua = fields.get("user_agent")
    if ua:
        fields["user_agent"] = str(ua)[:200]
    try:
        with _db_lock:
            _db.execute(
                "INSERT INTO usage_log (key_hash, key_prefix, deployment_id, input_tokens, output_tokens, "
                "status_code, stream, duration_ms, model, endpoint, stop_reason, error_type, client_ip, "
                "user_agent, request_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (ident["key_hash"], ident["key_prefix"], deployment_id, int(input_tokens or 0),
                 int(output_tokens or 0), status_code, bool(stream), duration_ms,
                 fields["model"], fields["endpoint"], fields["stop_reason"], fields["error_type"],
                 fields["client_ip"], fields["user_agent"], fields["request_id"]),
            )
            _maybe_prune()
            _db.commit()
    except Exception as e:
        logger.error("Usage log error: %s", e)


def db_execute(query, params=()):
    """Execute a DB query and return all rows. Thread-safe."""
    with _db_lock:
        return _db.execute(query, params).fetchall()


def db_execute_write(query, params=()):
    """Execute a DB write query and commit. Returns the cursor. Thread-safe."""
    with _db_lock:
        cur = _db.execute(query, params)
        _db.commit()
        return cur
