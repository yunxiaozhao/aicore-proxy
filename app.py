"""
Flask application — all HTTP route handlers for aicore-proxy.

Routes:
  POST /v1/messages              — main proxy endpoint (Anthropic Messages API)
  POST /v1/messages/count_tokens — pre-flight token count (Anthropic Token Count API)
  GET  /v1/models  (/models)     — list models (Anthropic + OpenAI compatible shape)
  GET  /v1/models/<id> (/models/<id>) — fetch one model entry
  GET  /health                   — health check (public: status only; details need a key)
  GET  /stats                    — deployment active connections + global counters (needs a key)
  GET  /admin/keys               — list API keys
  POST /admin/keys               — create API key
  DELETE /admin/keys/<key>       — delete API key
  GET  /admin/usage              — usage summary
  POST /admin/models/refresh     — force-refetch the SAP-derived model catalog
"""

import json
import time
import uuid
import secrets
import sqlite3
import ipaddress
import threading
from collections import deque
from functools import wraps

import requests as req_lib
from flask import Flask, request, Response, jsonify, g
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

from config import (
    DEPLOYMENT_IDS, RESOURCE_GROUP, VERBOSE, ENABLE_STATS,
    MAX_REQUEST_BODY_MB, AUTH_FAIL_LIMIT, AUTH_FAIL_WINDOW,
    auth_enabled, authenticate_api_key, validate_api_key, reset_api_keys_cache,
    admin_token_configured, validate_admin_token,
    hash_key, key_prefix, fast_key_digest,
    log_usage, db_execute, db_execute_write, logger,
    _db,
)
from proxy import (
    get_token, get_token_status, get_deployment_active, ensure_token_refresh,
    forward_to_sap, release_deployment, inject_sse_events, adapt_body,
)
from models import get_models, get_model, paginate, refresh_now, get_cache_status


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_REQUEST_BODY_MB * 1024 * 1024
app.json.sort_keys = False

_LOG_BODY_MAX = 8000  # max chars of request/response bodies written to VERBOSE logs


def _clip(s, n=_LOG_BODY_MAX):
    s = str(s)
    return s if len(s) <= n else f"{s[:n]}… [{len(s) - n} more chars]"


def _anthropic_error(status, etype, message):
    return jsonify({"type": "error", "error": {"type": etype, "message": message}}), status


# ---------------------------------------------------------------------------
# Request context: request id + real client IP
# ---------------------------------------------------------------------------

def _is_trusted_peer(addr):
    """Forwarding headers are only trusted from loopback/private peers
    (cloudflared, nginx, docker bridge). A directly-exposed proxy ignores them."""
    try:
        ip = ipaddress.ip_address(addr or "")
    except ValueError:
        return False
    return ip.is_loopback or ip.is_private


def _client_ip():
    peer = request.remote_addr or ""
    if _is_trusted_peer(peer):
        cf = request.headers.get("CF-Connecting-IP", "").strip()
        if cf:
            return cf[:64]
        xff = request.headers.get("X-Forwarded-For", "")
        if xff:
            return xff.split(",")[0].strip()[:64]
    return peer


@app.before_request
def _assign_request_context():
    ensure_token_refresh()
    g.request_id = f"req_{uuid.uuid4().hex[:24]}"
    g.client_ip = _client_ip()


@app.after_request
def _add_request_id(resp):
    rid = getattr(g, "request_id", None)
    if rid:
        resp.headers["request-id"] = rid
    return resp


def _usage_ctx(endpoint, model=None):
    return {
        "endpoint": endpoint,
        "model": model,
        "client_ip": getattr(g, "client_ip", None),
        "user_agent": request.headers.get("User-Agent", ""),
        "request_id": getattr(g, "request_id", None),
    }


@app.errorhandler(RequestEntityTooLarge)
def _too_large(_e):
    return _anthropic_error(413, "request_too_large",
                            f"Request body exceeds {MAX_REQUEST_BODY_MB} MB")


@app.errorhandler(Exception)
def _unhandled(e):
    if isinstance(e, HTTPException):
        return _anthropic_error(e.code or 500, "invalid_request_error" if (e.code or 500) < 500
                                else "api_error", e.description or e.name)
    logger.exception("Unhandled error (req=%s)", getattr(g, "request_id", "-"))
    return _anthropic_error(500, "api_error", "Internal proxy error")


def _read_json_body():
    """Parse the request body as a JSON object; None if absent/invalid."""
    try:
        body = request.get_json(silent=True)
    except RequestEntityTooLarge:
        raise
    except (RecursionError, ValueError):
        return None
    return body if isinstance(body, dict) else None


# ---------------------------------------------------------------------------
# Brute-force protection — per-IP failed-auth counters (in-memory, per worker).
# Two independent buckets: "client" (API keys) and "admin" (ADMIN_TOKEN).
#   client: once an IP is over the limit, invalid keys get 429 without any
#           expensive verification or DB logging; valid keys (cheap lookup)
#           still pass, so an attacker behind the same NAT can't lock out
#           legitimate users.
#   admin:  strict — over the limit, every request is refused (admin tokens
#           may be human-chosen and thus guessable).
# ---------------------------------------------------------------------------
_auth_failures = {}
_auth_failures_lock = threading.Lock()
_AUTH_FAIL_MAX_TRACKED = 10_000


def _auth_blocked(ip, bucket="client"):
    """True if `ip` has exceeded AUTH_FAIL_LIMIT failures in the window."""
    if not AUTH_FAIL_LIMIT:
        return False
    k = (bucket, ip)
    now = time.time()
    with _auth_failures_lock:
        dq = _auth_failures.get(k)
        if not dq:
            return False
        while dq and now - dq[0] > AUTH_FAIL_WINDOW:
            dq.popleft()
        if not dq:
            _auth_failures.pop(k, None)
            return False
        return len(dq) >= AUTH_FAIL_LIMIT


def _record_auth_failure(ip, bucket="client"):
    if not AUTH_FAIL_LIMIT:
        return
    k = (bucket, ip)
    now = time.time()
    with _auth_failures_lock:
        if len(_auth_failures) >= _AUTH_FAIL_MAX_TRACKED and k not in _auth_failures:
            # Drop entries whose window has fully expired, then oldest if still full.
            for old in [o for o, d in _auth_failures.items() if not d or now - d[-1] > AUTH_FAIL_WINDOW]:
                _auth_failures.pop(old, None)
            if len(_auth_failures) >= _AUTH_FAIL_MAX_TRACKED:
                _auth_failures.pop(next(iter(_auth_failures)))
        _auth_failures.setdefault(k, deque(maxlen=max(AUTH_FAIL_LIMIT, 1))).append(now)


def _rate_limited_response():
    resp, status = _anthropic_error(429, "rate_limit_error",
                                    "Too many failed authentication attempts; try again later")
    resp.headers["Retry-After"] = str(AUTH_FAIL_WINDOW)
    return resp, status


# ---------------------------------------------------------------------------
# Client authentication
# ---------------------------------------------------------------------------

def _extract_client_key():
    """Pull the client API key from `x-api-key` or `Authorization: Bearer …`."""
    key = request.headers.get("x-api-key") or ""
    if not key:
        auth_header = request.headers.get("Authorization", "")
        if auth_header.startswith("Bearer "):
            key = auth_header[7:].strip()
    return key


_INVALID_KEY_IDENTITY = {"key_hash": "", "key_prefix": "invalid-key", "name": "", "source": "invalid"}


def _require_client_auth(endpoint=None):
    """Authenticate the caller. Returns (identity_or_raw_key, error_response_or_None).

    identity is a dict when auth is enforced; when auth is disabled it's the raw
    key (possibly '') so usage can still be attributed. Failed attempts are
    rate-limited per client IP and, for API endpoints, recorded as 401s.
    """
    raw = _extract_client_key()
    if not auth_enabled():
        return raw, None
    ip = getattr(g, "client_ip", "")
    blocked = _auth_blocked(ip)
    ident = authenticate_api_key(raw, allow_slow=not blocked)
    if ident is None and blocked:
        return None, _rate_limited_response()
    if ident is None:
        _record_auth_failure(ip)
        if endpoint:
            log_usage(_INVALID_KEY_IDENTITY, None, 0, 0, 401, False, 0,
                      error_type="authentication_error", **_usage_ctx(endpoint))
        else:
            logger.info("req=%s auth failed path=%s ip=%s", getattr(g, "request_id", "-"),
                        request.path, ip)
        return None, _anthropic_error(401, "authentication_error", "Invalid API key")
    return ident, None


def _extract_admin_token():
    token = request.headers.get("X-Admin-Token", "")
    if not token:
        auth_header = request.headers.get("Authorization", "")
        if auth_header.startswith("Bearer "):
            token = auth_header[7:].strip()
    return token


def _caller_is_privileged():
    """True if the request carries a valid client key or admin token (no rate-limit side effects)."""
    if validate_admin_token(_extract_admin_token()):
        return True
    if not auth_enabled():
        return True
    key = _extract_client_key()
    # No slow (legacy PBKDF2) verification on this unauthenticated, unthrottled path.
    return bool(key) and authenticate_api_key(key, allow_slow=False) is not None


# ---------------------------------------------------------------------------
# Upstream helpers
# ---------------------------------------------------------------------------

def _sap_headers(token):
    return {
        "Authorization": f"Bearer {token}",
        "ai-resource-group": RESOURCE_GROUP,
        "Content-Type": "application/json",
    }


def _elapsed_ms(start):
    return int((time.time() - start) * 1000)


def _upstream_error_type(content):
    """Best-effort extraction of an error type from an upstream error body."""
    try:
        data = json.loads(content)
    except (ValueError, TypeError):
        return "upstream_error"
    if isinstance(data, dict):
        err = data.get("error")
        if isinstance(err, dict) and err.get("type"):
            return str(err["type"])[:64]
        if isinstance(err, dict) and err.get("code"):
            return str(err["code"])[:64]
        if data.get("type") and data.get("type") != "error":
            return str(data["type"])[:64]
        if data.get("message"):
            return "upstream_error"
    return "upstream_error"


def _passthrough_error(sap_resp, content):
    ctype = sap_resp.headers.get("Content-Type", "application/json")
    if not ctype.startswith(("application/json", "text/plain")):
        ctype = "application/json"
    return Response(content, status=sap_resp.status_code, content_type=ctype)


def _parse_usage(content):
    try:
        data = json.loads(content)
        usage = data.get("usage") or {}
        return (int(usage.get("input_tokens", 0) or 0), int(usage.get("output_tokens", 0) or 0),
                data.get("stop_reason"))
    except (ValueError, TypeError, AttributeError):
        return 0, 0, None


# ---------------------------------------------------------------------------
# /v1/messages
# ---------------------------------------------------------------------------

@app.route("/v1/messages", methods=["POST"])
def messages():
    """Main proxy endpoint: receive Anthropic Messages API requests, forward to SAP AI Core."""
    ident, auth_err = _require_client_auth("messages")
    if auth_err:
        return auth_err

    body = _read_json_body()
    if body is None:
        return _anthropic_error(400, "invalid_request_error", "Invalid JSON body")

    token = get_token()
    if not token:
        log_usage(ident, None, 0, 0, 503, bool(body.get("stream")), 0,
                  error_type="no_upstream_token",
                  **_usage_ctx("messages", body.get("model") if isinstance(body.get("model"), str) else None))
        return _anthropic_error(503, "api_error", "No SAP token available yet, try again shortly")

    # Snapshot the raw incoming body BEFORE adapt_body mutates it, so debug
    # logs show exactly what the client sent (useful when isolating a 400).
    if VERBOSE:
        try:
            raw_body_dump = json.dumps(body, ensure_ascii=False)
        except Exception as _e:
            raw_body_dump = f"<unserializable: {_e}>"
        raw_client_headers = {k: v for k, v in request.headers.items()
                              if k.lower() not in ("authorization", "x-api-key", "cookie",
                                                   "x-admin-token")}
        logger.debug("req=%s === incoming request ===\n  client headers: %s\n  raw body keys: %s\n"
                     "  raw body: %s", g.request_id, json.dumps(raw_client_headers, ensure_ascii=False),
                     list(body.keys()), _clip(raw_body_dump))

    body, is_stream, req_model = adapt_body(body)
    ctx = _usage_ctx("messages", req_model)
    req_start = time.time()
    headers = _sap_headers(token)

    if VERBOSE:
        msgs = body.get("messages")
        tools = body.get("tools")
        per_field_dump = "\n".join(
            f"    [{k}] = {_clip(json.dumps(v, ensure_ascii=False), 2000)}" for k, v in body.items())
        logger.debug("req=%s >>> model=%r stream=%s messages=%s tools=%s\n  adapted body per field:\n%s",
                     g.request_id, req_model, is_stream,
                     len(msgs) if isinstance(msgs, list) else 0,
                     len(tools) if isinstance(tools, list) else 0, per_field_dump)

    try:
        sap_resp, dep_id = forward_to_sap(headers, body, stream=is_stream, model_hint=req_model)
    except req_lib.Timeout:
        log_usage(ident, None, 0, 0, 504, is_stream, _elapsed_ms(req_start),
                  error_type="upstream_timeout", **ctx)
        return _anthropic_error(504, "timeout_error", "Upstream SAP AI Core timeout")
    except req_lib.RequestException as e:
        logger.warning("req=%s upstream request failed: %r", g.request_id, e)
        log_usage(ident, None, 0, 0, 502, is_stream, _elapsed_ms(req_start),
                  error_type="upstream_unreachable", **ctx)
        return _anthropic_error(502, "api_error", "Upstream SAP AI Core request failed")

    if VERBOSE:
        logger.debug("req=%s <<< status: %s response headers: %s", g.request_id,
                     sap_resp.status_code, dict(sap_resp.headers))

    if sap_resp.status_code != 200:
        try:
            content = sap_resp.content
        except req_lib.RequestException:
            content = b'{"type":"error","error":{"type":"api_error","message":"Upstream error"}}'
        finally:
            release_deployment(dep_id)
        # SAP/Bedrock sometimes puts the real error type in headers like x-amzn-errortype.
        logger.warning("req=%s <<< %s error on deployment %s (x-amzn-errortype=%s): %s",
                       g.request_id, sap_resp.status_code, dep_id,
                       sap_resp.headers.get("x-amzn-errortype", "-"),
                       _clip(content.decode("utf-8", errors="replace"), 4000))
        log_usage(ident, dep_id, 0, 0, sap_resp.status_code, is_stream, _elapsed_ms(req_start),
                  error_type=_upstream_error_type(content), **ctx)
        return _passthrough_error(sap_resp, content)

    # Success: streaming
    if is_stream:
        return Response(
            inject_sse_events(sap_resp, dep_id, ident, req_start, usage_ctx=ctx),
            status=200, headers={
                "Content-Type": "text/event-stream; charset=utf-8",
                # no-transform: forbid intermediaries (Cloudflare, corporate
                # proxies) from compressing/buffering the event stream.
                "Cache-Control": "no-cache, no-transform",
                "X-Accel-Buffering": "no",
            })

    # Success: non-streaming — retry once on truncated chunked transfer
    content = None
    for attempt in range(2):
        try:
            content = sap_resp.content
            break
        except req_lib.exceptions.ChunkedEncodingError as e:
            logger.warning("req=%s non-streaming response truncated (attempt %d): %s",
                           g.request_id, attempt + 1, e)
            sap_resp.close()
            release_deployment(dep_id)
            if attempt == 1:
                log_usage(ident, dep_id, 0, 0, 502, False, _elapsed_ms(req_start),
                          error_type="upstream_truncated", **ctx)
                return _anthropic_error(502, "api_error", "Upstream response truncated after retry")
            try:
                sap_resp, dep_id = forward_to_sap(headers, body, stream=False, model_hint=req_model)
            except req_lib.Timeout:
                log_usage(ident, None, 0, 0, 504, False, _elapsed_ms(req_start),
                          error_type="upstream_timeout", **ctx)
                return _anthropic_error(504, "timeout_error", "Upstream SAP AI Core timeout on retry")
            except req_lib.RequestException as e2:
                logger.warning("req=%s upstream retry failed: %r", g.request_id, e2)
                log_usage(ident, None, 0, 0, 502, False, _elapsed_ms(req_start),
                          error_type="upstream_unreachable", **ctx)
                return _anthropic_error(502, "api_error", "Upstream retry failed")
            if sap_resp.status_code != 200:
                err_content = sap_resp.content
                release_deployment(dep_id)
                logger.warning("req=%s <<< %s error on retry: %s", g.request_id,
                               sap_resp.status_code,
                               _clip(err_content.decode("utf-8", errors="replace"), 2000))
                log_usage(ident, dep_id, 0, 0, sap_resp.status_code, False, _elapsed_ms(req_start),
                          error_type=_upstream_error_type(err_content), **ctx)
                return _passthrough_error(sap_resp, err_content)

    release_deployment(dep_id)
    input_tokens, output_tokens, stop_reason = _parse_usage(content)
    log_usage(ident, dep_id, input_tokens, output_tokens, 200, False, _elapsed_ms(req_start),
              stop_reason=stop_reason, **ctx)
    return Response(content, status=200,
                    content_type=sap_resp.headers.get("Content-Type", "application/json"))


# ---------------------------------------------------------------------------
# Anthropic-style Models API — advertises which model names this proxy accepts
# in the `model` field of /v1/messages. Purely informational: actual upstream
# routing is decided by DEPLOYMENT_IDS / DEPLOYMENT_IDS_BY_MODEL, not by which
# entries are listed here. Response shape mirrors Anthropic's own /v1/models
# (see https://platform.claude.com/docs/en/api/models/list).
# ---------------------------------------------------------------------------

@app.route("/v1/models", methods=["GET"], strict_slashes=False)
@app.route("/models", methods=["GET"], strict_slashes=False)
def list_models():
    """List available models.

    Anthropic-style cursor paging (?after_id, ?before_id, ?limit) is honoured;
    the response also carries OpenAI's `"object": "list"` so OpenAI-style
    clients (which configure a base URL with or without /v1 and call
    `<base>/models`) recognise it. Without an explicit ?limit, all models are
    returned in one page: OpenAI clients never paginate.
    """
    _ident, auth_err = _require_client_auth()
    if auth_err:
        return auth_err
    after_id = request.args.get("after_id")
    before_id = request.args.get("before_id")
    limit = request.args.get("limit", 1000, type=int)
    page, has_more, first_id, last_id = paginate(
        get_models(), after_id=after_id, before_id=before_id, limit=limit
    )
    return jsonify({
        "object": "list",
        "data": page,
        "has_more": has_more,
        "first_id": first_id,
        "last_id": last_id,
    })


@app.route("/v1/models/<path:model_id>", methods=["GET"])
@app.route("/models/<path:model_id>", methods=["GET"])
def get_model_route(model_id):
    """Fetch one model entry by id. 404 if not in the catalog."""
    _ident, auth_err = _require_client_auth()
    if auth_err:
        return auth_err
    model_id = model_id.rstrip("/")
    m = get_model(model_id)
    if m is None:
        return _anthropic_error(404, "not_found_error", f"model '{model_id[:200]}' not found")
    return jsonify(m)


# ---------------------------------------------------------------------------
# Token Count API — POST /v1/messages/count_tokens
#
# Anthropic's own count_tokens endpoint counts input tokens WITHOUT generating
# any output, so clients can size prompts before spending on a real call. SAP
# AI Core / Bedrock does not expose a native pre-invocation counter — usage is
# only reported in a real response's `usage` field. We reproduce the API's
# semantics by issuing a `max_tokens=1` upstream call, reading `usage.input_tokens`
# from the reply, and returning it in the standard shape.
#
# Cost note: this costs 1 output token per call. Usage is logged with
# endpoint="count_tokens" so it can be separated from real traffic.
# ---------------------------------------------------------------------------

@app.route("/v1/messages/count_tokens", methods=["POST"])
def count_tokens():
    """Anthropic Token Count API — returns {"input_tokens": <n>} for the prompt."""
    ident, auth_err = _require_client_auth("count_tokens")
    if auth_err:
        return auth_err

    body = _read_json_body()
    if body is None:
        return _anthropic_error(400, "invalid_request_error", "Invalid JSON body")

    token = get_token()
    if not token:
        return _anthropic_error(503, "api_error", "No SAP token available yet, try again shortly")

    if VERBOSE:
        try:
            raw = json.dumps(body, ensure_ascii=False)
        except Exception:
            raw = "<unserializable>"
        logger.debug("req=%s count_tokens request: %s", g.request_id, _clip(raw))

    # Reuse the same body adapter so field stripping / system-role merging /
    # cache_control removal all match /v1/messages behavior. Then coerce to a
    # minimal probe: max_tokens=1, no streaming.
    body, _ignored_stream, req_model = adapt_body(body)
    body["max_tokens"] = 1
    ctx = _usage_ctx("count_tokens", req_model)

    req_start = time.time()
    try:
        sap_resp, dep_id = forward_to_sap(_sap_headers(token), body, stream=False, model_hint=req_model)
    except req_lib.Timeout:
        log_usage(ident, None, 0, 0, 504, False, _elapsed_ms(req_start),
                  error_type="upstream_timeout", **ctx)
        return _anthropic_error(504, "timeout_error", "Upstream SAP AI Core timeout")
    except req_lib.RequestException as e:
        logger.warning("req=%s upstream request failed: %r", g.request_id, e)
        log_usage(ident, None, 0, 0, 502, False, _elapsed_ms(req_start),
                  error_type="upstream_unreachable", **ctx)
        return _anthropic_error(502, "api_error", "Upstream SAP AI Core request failed")

    try:
        content = sap_resp.content
    except req_lib.RequestException:
        log_usage(ident, dep_id, 0, 0, 502, False, _elapsed_ms(req_start),
                  error_type="upstream_truncated", **ctx)
        return _anthropic_error(502, "api_error", "Upstream response truncated")
    finally:
        release_deployment(dep_id)

    if sap_resp.status_code != 200:
        # Forward the upstream error verbatim so clients see the real cause.
        log_usage(ident, dep_id, 0, 0, sap_resp.status_code, False, _elapsed_ms(req_start),
                  error_type=_upstream_error_type(content), **ctx)
        return _passthrough_error(sap_resp, content)

    input_tokens, output_tokens, _stop = _parse_usage(content)
    log_usage(ident, dep_id, input_tokens, output_tokens, 200, False, _elapsed_ms(req_start), **ctx)
    return jsonify({"input_tokens": input_tokens})


# ---------------------------------------------------------------------------
# Health / stats
# ---------------------------------------------------------------------------

def _global_counters():
    if not (ENABLE_STATS and _db):
        return {}
    try:
        row = db_execute(
            "SELECT COUNT(*), COALESCE(SUM(input_tokens),0), COALESCE(SUM(output_tokens),0) FROM usage_log"
        )
        return {"total_requests": row[0][0], "total_input_tokens": row[0][1],
                "total_output_tokens": row[0][2]}
    except Exception:
        return {}


@app.route("/health", methods=["GET"])
def health():
    """Health check. Always 200 (process is up) so Docker healthchecks work.

    Unauthenticated callers only get {"status", "has_token"}. Callers with a
    valid client API key or the admin token (or any caller when auth is
    disabled) get the full diagnostic view; add `?verbose=1` for per-deployment
    active counts, resource group and the /v1/models cache state.
    """
    has_token, token_error = get_token_status()
    result = {"status": "ok", "has_token": has_token}
    if not _caller_is_privileged():
        return jsonify(result)
    result.update({
        "token_error": token_error,
        "deployments": len(DEPLOYMENT_IDS),
        "auth_enabled": auth_enabled(),
        "stats_enabled": ENABLE_STATS,
    })
    if request.args.get("verbose") in ("1", "true", "yes"):
        result["deployments_active"] = get_deployment_active()
        result["resource_group"] = RESOURCE_GROUP
        # Does NOT force a refresh — reports whatever is currently cached.
        result["models_cache"] = get_cache_status()
    return jsonify(result)


@app.route("/stats", methods=["GET"])
def stats():
    """Per-deployment active connections and global counters (requires a client key)."""
    if not validate_admin_token(_extract_admin_token()):
        _ident, auth_err = _require_client_auth()
        if auth_err:
            return auth_err
    result = {"deployments_active": get_deployment_active()}
    result.update(_global_counters())
    return jsonify(result)


# ---------------------------------------------------------------------------
# Admin API (requires ENABLE_STATS=true AND a valid ADMIN_TOKEN)
#
# Auth: send the admin token in the `X-Admin-Token` header, or in
#       `Authorization: Bearer <token>`. If ADMIN_TOKEN isn't configured, every
#       /admin/* route returns 403 — the interface is off by default. Failed
#       attempts count toward the same per-IP limit as client keys.
#
# Responses NEVER include a stored key in plaintext. The plaintext of a newly
# created key is returned exactly once, in the POST /admin/keys response.
# ---------------------------------------------------------------------------

def require_admin(fn):
    """Gate an admin route on ENABLE_STATS + ADMIN_TOKEN header check."""
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if not ENABLE_STATS or not _db:
            return jsonify({"error": "Stats not enabled"}), 404
        if not admin_token_configured():
            return jsonify({"error": "Admin API disabled (ADMIN_TOKEN not set)"}), 403
        ip = getattr(g, "client_ip", "")
        if _auth_blocked(ip, "admin"):
            return _rate_limited_response()
        if not validate_admin_token(_extract_admin_token()):
            _record_auth_failure(ip, "admin")
            logger.warning("req=%s admin auth failed path=%s ip=%s", g.request_id, request.path, ip)
            return jsonify({"error": "Unauthorized"}), 401
        return fn(*args, **kwargs)
    return wrapper


_MIN_CUSTOM_KEY_LEN = 32
_MAX_KEY_LEN = 256


@app.route("/admin/keys", methods=["GET"])
@require_admin
def admin_list_keys():
    """List all API keys. Only the masked key_prefix is returned — never the raw key."""
    rows = db_execute(
        "SELECT key_hash, key_prefix, name, created_at, enabled, key_fast IS NOT NULL "
        "FROM api_keys ORDER BY created_at"
    )
    return jsonify([{
        "key_hash": r[0],
        "key_prefix": r[1],
        "name": r[2],
        "created_at": r[3],
        "enabled": bool(r[4]),
        "fast_lookup": bool(r[5]),
    } for r in rows])


@app.route("/admin/keys", methods=["POST"])
@require_admin
def admin_create_key():
    """Create a new API key. Body: {"name": "..."}. The plaintext key is returned once here."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        data = {}
    name = data.get("name", "unnamed")
    if not isinstance(name, str) or not name.strip() or len(name) > 100:
        return jsonify({"error": "name must be a non-empty string of at most 100 chars"}), 400
    # Caller-supplied keys (e.g. for migration) must be long enough to be unguessable;
    # prefer server-generated ones.
    key = data.get("key")
    if key is not None:
        if (not isinstance(key, str) or not (_MIN_CUSTOM_KEY_LEN <= len(key) <= _MAX_KEY_LEN)
                or key != key.strip() or "," in key or not key.isprintable()):
            return jsonify({"error": f"custom key must be {_MIN_CUSTOM_KEY_LEN}-{_MAX_KEY_LEN} "
                                     "printable chars without whitespace padding or commas"}), 400
    else:
        key = f"sk-{secrets.token_urlsafe(32)}"
    kh = hash_key(key)
    kp = key_prefix(key)
    try:
        db_execute_write(
            "INSERT INTO api_keys (key_hash, key_prefix, name, key_fast) VALUES (?, ?, ?, ?)",
            (kh, kp, name.strip(), fast_key_digest(key)),
        )
    except sqlite3.IntegrityError:
        return jsonify({"error": "Key already exists"}), 409
    reset_api_keys_cache()
    logger.info("req=%s admin created key %s name=%r", g.request_id, kp, name.strip())
    # This is the ONLY time we ever return the plaintext key.
    return jsonify({
        "key": key,
        "key_hash": kh,
        "key_prefix": kp,
        "name": name.strip(),
        "warning": "Store this key now — it will not be shown again.",
    }), 201


@app.route("/admin/keys/<identifier>", methods=["DELETE"])
@require_admin
def admin_delete_key(identifier):
    """Delete an API key. `identifier` is either the full key_hash or (fallback) a raw key."""
    if len(identifier) > _MAX_KEY_LEN:
        return jsonify({"error": "Key not found"}), 404
    candidates = []
    if len(identifier) == 64 and all(c in "0123456789abcdef" for c in identifier.lower()):
        candidates.append(("key_hash", identifier.lower()))
    candidates.append(("key_fast", fast_key_digest(identifier)))
    candidates.append(("key_hash", None))  # lazily computed PBKDF2 (legacy rows)
    for col, val in candidates:
        if val is None:
            val = hash_key(identifier)
        rows = db_execute(f"SELECT key_hash FROM api_keys WHERE {col} = ?", (val,))
        if rows:
            kh = rows[0][0]
            db_execute_write("DELETE FROM api_keys WHERE key_hash = ?", (kh,))
            reset_api_keys_cache()
            logger.info("req=%s admin deleted key %s…", g.request_id, kh[:12])
            return jsonify({"deleted": kh})
    return jsonify({"error": "Key not found"}), 404


_GROUP_BY = {
    # name: (select-expr, output-field)
    "day": ("DATE(timestamp, 'localtime')", "date"),
    "hour": ("STRFTIME('%Y-%m-%d %H:00', timestamp, 'localtime')", "hour"),
    "model": ("COALESCE(model, '')", "model"),
    "deployment": ("COALESCE(deployment_id, '')", "deployment_id"),
    "endpoint": ("COALESCE(endpoint, '')", "endpoint"),
    "status": ("status_code", "status_code"),
}


@app.route("/admin/usage", methods=["GET"])
@require_admin
def admin_usage():
    """Usage summary.

    Query params:
      ?key_hash=xxx | ?key=xxx   filter by key (raw key is hashed server-side)
      ?days=N                    last N days (1-3650)
      ?model=xxx                 filter by requested model
      ?group_by=day,model,...    any of: day, hour, model, deployment, endpoint, status
                                 (comma-separated; results are always also split by key)
    Day/hour buckets use the container's local time zone (mount /etc/localtime).
    """
    key_hash_filter = request.args.get("key_hash")
    raw_key_filter = request.args.get("key")
    if raw_key_filter and not key_hash_filter:
        key_hash_filter = hash_key(raw_key_filter[:_MAX_KEY_LEN])
    days = request.args.get("days", type=int)
    model_filter = request.args.get("model")
    groups = [x.strip() for x in request.args.get("group_by", "").split(",") if x.strip()]
    unknown = [x for x in groups if x not in _GROUP_BY]
    if unknown:
        return jsonify({"error": f"unknown group_by value(s): {unknown}; "
                                 f"allowed: {sorted(_GROUP_BY)}"}), 400
    if days is not None and not (1 <= days <= 3650):
        return jsonify({"error": "days must be between 1 and 3650"}), 400

    params, conditions = [], []
    if key_hash_filter:
        conditions.append("key_hash = ?")
        params.append(key_hash_filter)
    if days:
        conditions.append("timestamp >= datetime('now', ?)")
        params.append(f"-{days} days")
    if model_filter:
        conditions.append("model = ?")
        params.append(model_filter)
    where = (" WHERE " + " AND ".join(conditions)) if conditions else ""

    group_exprs = [_GROUP_BY[x][0] for x in groups]
    group_fields = [_GROUP_BY[x][1] for x in groups]
    select_groups = "".join(f"{e} AS g{i}, " for i, e in enumerate(group_exprs))
    group_clause = ", ".join([f"g{i}" for i in range(len(group_exprs))] + ["key_hash"])
    order_parts = []
    for i, x in enumerate(groups):
        order_parts.append(f"g{i} DESC" if x in ("day", "hour") else f"g{i}")
    order_parts.append("requests DESC")
    query = (
        f"SELECT {select_groups}key_hash, COALESCE(MAX(key_prefix), '') AS prefix, "
        f"COUNT(*) AS requests, "
        f"SUM(CASE WHEN status_code = 200 THEN 1 ELSE 0 END) AS ok, "
        f"COALESCE(SUM(input_tokens),0), COALESCE(SUM(output_tokens),0), "
        f"COALESCE(AVG(duration_ms),0) "
        f"FROM usage_log{where} GROUP BY {group_clause} ORDER BY {', '.join(order_parts)}"
    )
    rows = db_execute(query, params)
    n = len(group_exprs)
    out = []
    for r in rows:
        item = {f: r[i] for i, f in enumerate(group_fields)}
        item.update({
            "key_hash": r[n], "key_prefix": r[n + 1], "requests": r[n + 2],
            "errors": r[n + 2] - (r[n + 3] or 0),
            "input_tokens": r[n + 4], "output_tokens": r[n + 5],
            "avg_duration_ms": round(r[n + 6]),
        })
        out.append(item)
    return jsonify(out)


@app.route("/admin/models/refresh", methods=["POST"])
@require_admin
def admin_refresh_models():
    """Force a bypass-TTL refresh of the SAP-derived model catalog."""
    try:
        models = refresh_now()
        return jsonify({
            "refreshed": True,
            "count": len(models),
            "cache": get_cache_status(),
        })
    except Exception:
        logger.exception("admin_refresh_models failed")
        return jsonify({"refreshed": False, "error": "Model refresh failed"}), 502


if __name__ == "__main__":
    get_token()
    app.run(host="0.0.0.0", port=6655)
