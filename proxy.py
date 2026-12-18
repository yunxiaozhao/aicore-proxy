"""
Core proxy logic: deployment selection, OAuth2 token management,
SAP AI Core request forwarding, SSE stream processing, and body adaptation.

Architecture:
  Client (Claude Code / SDK)
    |
    |  POST /v1/messages (Anthropic format)
    v
  [This Proxy]  --- OAuth2 client_credentials ---> SAP XSUAA
    |
    |  POST /v2/inference/deployments/{id}/invoke[-with-response-stream]
    v
  SAP AI Core (Claude model deployment)
"""

import json
import time
import queue
import threading
import requests as req_lib
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from config import (
    CLIENT_ID, CLIENT_SECRET, AUTH_URL, AI_API_URL,
    DEPLOYMENT_IDS, DEPLOYMENT_IDS_BY_MODEL, MODEL_KEYWORDS,
    RESOURCE_GROUP, VERBOSE, ENABLE_STATS,
    SMOOTH_STREAM, SMOOTH_STREAM_CHARS, SMOOTH_STREAM_DELAY_MS,
    SSE_PING_INTERVAL, SSE_INITIAL_PADDING,
    log_usage, logger,
)


# ---------------------------------------------------------------------------
# Least-connections deployment selector (thread-safe)
# ---------------------------------------------------------------------------
_deployment_active = {dep_id: 0 for dep_id in DEPLOYMENT_IDS}
_deployment_lock = threading.Lock()


def _resolve_pool(model_hint):
    """Return the deployment pool to load-balance across for this request.

    - In flat mode (no per-model config), always returns DEPLOYMENT_IDS.
    - In model-aware mode, scans model_hint for "opus"/"sonnet"/"haiku" and
      returns that pool. Falls back to DEPLOYMENT_IDS if there's no match or
      the matched pool is empty.
    """
    if not DEPLOYMENT_IDS_BY_MODEL or not model_hint or not isinstance(model_hint, str):
        return DEPLOYMENT_IDS
    hint = model_hint.lower()
    for kw in MODEL_KEYWORDS:
        if kw in hint:
            pool = DEPLOYMENT_IDS_BY_MODEL.get(kw)
            if pool:
                return pool
            break
    return DEPLOYMENT_IDS


def _next_deployment(model_hint=None):
    """Pick the deployment with the fewest active requests (least-connections).

    Increments the active count atomically before returning.
    Caller MUST call _release_deployment() when the request completes.

    If model-aware mode is configured and `model_hint` matches a known model
    keyword, the pick is restricted to the matching pool.
    """
    pool = _resolve_pool(model_hint)
    with _deployment_lock:
        dep = min(pool, key=lambda d: _deployment_active[d])
        _deployment_active[dep] += 1
        return dep


def _release_deployment(dep_id):
    """Decrement active request count when a request completes."""
    if dep_id is None:
        return
    with _deployment_lock:
        if dep_id in _deployment_active:
            _deployment_active[dep_id] = max(0, _deployment_active[dep_id] - 1)


def get_deployment_active():
    """Return a snapshot of per-deployment active request counts."""
    with _deployment_lock:
        return dict(_deployment_active)


# ---------------------------------------------------------------------------
# OAuth2 Token Management
#
# - A background daemon thread auto-refreshes the token 5 minutes before expiry
# - If the thread hasn't obtained a token yet, the request thread fetches one
#   synchronously — but only one fetch runs at a time, and after a failure
#   further synchronous fetches are suppressed for _SYNC_FETCH_COOLDOWN seconds
#   so bad credentials don't turn every client request into an XSUAA call.
# - On refresh failure, retries with exponential backoff (30s -> 60s -> ... -> 300s cap)
# ---------------------------------------------------------------------------
_token = None
_token_expires = 0
_token_lock = threading.Lock()
_refresh_started = False
_refresh_lock = threading.Lock()
_fetch_lock = threading.Lock()
_last_token_error = None
_last_fetch_failure = 0.0
_SYNC_FETCH_COOLDOWN = 15

# Retry-enabled session for token requests to handle transient SSL/timeout errors
_auth_session = req_lib.Session()
_auth_retry = Retry(
    total=3,
    backoff_factor=2,           # waits 0s, 2s, 4s between retries
    status_forcelist=[502, 503, 504],
    allowed_methods=["POST"],
)
_auth_session.mount("https://", HTTPAdapter(max_retries=_auth_retry))
_auth_session.mount("http://", HTTPAdapter(max_retries=_auth_retry))

# Connection-pooled session for upstream API requests (avoids per-request TCP setup)
_api_session = req_lib.Session()
_api_adapter = HTTPAdapter(pool_connections=10, pool_maxsize=50)
_api_session.mount("https://", _api_adapter)
_api_session.mount("http://", _api_adapter)


def _sanitize_token_error(e):
    """Short, URL-free description of a token fetch failure."""
    if isinstance(e, req_lib.HTTPError) and e.response is not None:
        return f"HTTP {e.response.status_code} from token endpoint"
    if isinstance(e, req_lib.Timeout):
        return "timeout contacting token endpoint"
    if isinstance(e, req_lib.ConnectionError):
        return "connection error contacting token endpoint"
    return type(e).__name__


def _fetch_token():
    """Request an OAuth2 access_token from SAP XSUAA (client_credentials grant)."""
    global _token, _token_expires, _last_token_error, _last_fetch_failure
    try:
        resp = _auth_session.post(
            f"{AUTH_URL}/oauth/token?grant_type=client_credentials",
            auth=(CLIENT_ID, CLIENT_SECRET),
            timeout=60,
        )
        resp.raise_for_status()
        data = resp.json()
        new_token = data.get("access_token") if isinstance(data, dict) else None
        if not new_token:
            raise req_lib.RequestException("token response missing access_token")
        try:
            expires_in = int(data.get("expires_in", 43200))
        except (TypeError, ValueError):
            expires_in = 43200
    except Exception as e:
        with _token_lock:
            _last_token_error = _sanitize_token_error(e)
            _last_fetch_failure = time.time()
        raise
    with _token_lock:
        _token = new_token
        _token_expires = time.time() + expires_in - 300
        _last_token_error = None
    logger.info("Token refreshed, expires in %ss", expires_in)
    return new_token


def _refresh_loop():
    """Background daemon thread loop: periodically refreshes the token."""
    retry_delay = 30
    while True:
        try:
            _fetch_token()
            retry_delay = 30
        except Exception as e:
            logger.warning("Token refresh error: %s (retry in %ss)", e, retry_delay)
            time.sleep(retry_delay)
            retry_delay = min(retry_delay * 2, 300)
            continue
        with _token_lock:
            sleep_time = max(60, _token_expires - time.time())
        time.sleep(sleep_time)


def _ensure_refresh_thread():
    """Ensure the token refresh daemon thread is started (only once)."""
    global _refresh_started
    with _refresh_lock:
        if not _refresh_started:
            _refresh_started = True
            t = threading.Thread(target=_refresh_loop, daemon=True)
            t.start()


def ensure_token_refresh():
    """Public: start the background token refresher if it isn't running yet."""
    if not _refresh_started:
        _ensure_refresh_thread()


def _current_token():
    with _token_lock:
        if _token is not None and time.time() <= _token_expires:
            return _token
    return None


def get_token():
    """Get the current valid access_token.

    1. Ensure the background refresh thread is started
    2. If token is None or expired, fetch one synchronously (single-flight,
       with a cooldown after failures)
    3. Return the token (may be None; caller must handle this)
    """
    _ensure_refresh_thread()
    token = _current_token()
    if token:
        return token
    with _token_lock:
        in_cooldown = time.time() - _last_fetch_failure < _SYNC_FETCH_COOLDOWN
    if in_cooldown:
        return None
    with _fetch_lock:
        token = _current_token()  # another request may have just fetched it
        if token:
            return token
        try:
            return _fetch_token()
        except Exception as e:
            logger.warning("Synchronous token fetch error: %s", e)
            return None


def get_token_status():
    """Return (has_token, last_error) for health check."""
    with _token_lock:
        return _token is not None, _last_token_error


# ---------------------------------------------------------------------------
# SAP AI Core request forwarding
# ---------------------------------------------------------------------------

def forward_to_sap(headers, body, stream, model_hint=None):
    """Forward the request to SAP AI Core; auto-retry once on 401 after refreshing the token.

    `model_hint` is the original request's "model" string (already stripped from
    body); used only to pick a deployment pool in model-aware mode.

    Returns (requests.Response, deployment_id) tuple.
    Raises req_lib.Timeout or req_lib.RequestException on failure.
    """
    deployment_id = _next_deployment(model_hint)
    subpath = "invoke-with-response-stream" if stream else "invoke"
    target_url = f"{AI_API_URL}/v2/inference/deployments/{deployment_id}/{subpath}"
    if VERBOSE:
        try:
            body_size = len(json.dumps(body, ensure_ascii=False))
        except Exception:
            body_size = -1
        logger.debug("-> deployment: %s target URL: %s stream=%s model_hint=%r body size (chars)=%s",
                     deployment_id, target_url, stream, model_hint, body_size)
    try:
        # (connect timeout, read timeout) — read timeout is per-socket-read, so
        # long streams are fine as long as bytes keep arriving.
        sap_resp = _api_session.post(target_url, headers=headers, json=body, stream=stream,
                                     timeout=(15, 300))
        if sap_resp.status_code == 401:
            logger.info("401 from deployment %s, refreshing token and retrying", deployment_id)
            sap_resp.close()  # release the pooled connection before retrying
            new_token = _fetch_token()
            headers["Authorization"] = f"Bearer {new_token}"
            sap_resp = _api_session.post(target_url, headers=headers, json=body, stream=stream,
                                         timeout=(15, 300))
    except Exception:
        _release_deployment(deployment_id)
        raise
    return sap_resp, deployment_id


def release_deployment(dep_id):
    """Public wrapper for releasing a deployment slot."""
    _release_deployment(dep_id)


# ---------------------------------------------------------------------------
# SSE stream processing
# ---------------------------------------------------------------------------

# Upstream `event: error` type → status recorded in usage_log.
_STREAM_ERROR_STATUS = {
    "overloaded_error": 529,
    "rate_limit_error": 429,
    "invalid_request_error": 400,
    "authentication_error": 401,
    "permission_error": 403,
    "not_found_error": 404,
    "request_too_large": 413,
    "timeout_error": 504,
    "api_error": 500,
}

_TICK = object()  # keep-alive tick marker yielded by _iter_upstream


def _iter_upstream(sap_resp, ping_interval):
    """Yield raw upstream byte chunks; yield _TICK after `ping_interval`s of silence.

    With ping_interval <= 0 this is a plain pass-through of iter_content.
    Otherwise a reader thread (a greenlet under gunicorn+gevent) pumps chunks
    into a queue so the consumer can wake up on a timeout and emit keep-alives.
    """
    if ping_interval <= 0:
        yield from sap_resp.iter_content(chunk_size=None)
        return

    q = queue.Queue()
    stop = threading.Event()

    def _reader():
        try:
            # chunk_size=None -> yield as soon as bytes arrive from the socket.
            for c in sap_resp.iter_content(chunk_size=None):
                if stop.is_set():
                    return
                q.put(("data", c))
        except BaseException as e:  # forwarded to the consumer
            q.put(("error", e))
        else:
            q.put(("end", None))

    t = threading.Thread(target=_reader, daemon=True)
    t.start()
    try:
        while True:
            try:
                kind, val = q.get(timeout=ping_interval)
            except queue.Empty:
                yield _TICK
                continue
            if kind == "data":
                yield val
            elif kind == "error":
                raise val
            else:
                return
    finally:
        stop.set()


def inject_sse_events(sap_resp, deployment_id, client_key="", req_start=None, usage_ctx=None):
    """Convert SAP/Bedrock SSE stream to standard Anthropic SSE format.

    SAP returns:   data: {"type":"message_start",...}\\n\\n
    Anthropic:     event: message_start\\ndata: {"type":"message_start",...}\\n\\n

    Uses raw byte streaming (iter_content) rather than iter_lines() because:
    - iter_lines() buffers until a newline lands, and won't flush the LAST
      event until the upstream connection closes -> Claude Code sees the
      whole reply arrive at once instead of token-by-token.
    - Multi-byte UTF-8 characters (e.g. CJK) that straddle a chunk boundary
      can also stall iter_lines() until more bytes arrive.

    Also: emits `event: ping` right after message_start and whenever upstream
    is silent for SSE_PING_INTERVAL seconds (like Anthropic's own API), and
    records the stream's real outcome (completed / client closed / upstream
    error) in the usage log.

    `client_key` is an identity dict or raw key; `usage_ctx` is a dict of
    extra log_usage fields (model, endpoint, client_ip, user_agent, request_id).
    """
    usage_ctx = dict(usage_ctx or {})
    usage = {"input": 0, "output": 0}
    state = {"started": False, "stopped": False, "stop_reason": None, "error_type": None,
             "status": None}
    buffer = b""
    delay_s = SMOOTH_STREAM_DELAY_MS / 1000.0
    ping_bytes = b'event: ping\ndata: {"type": "ping"}\n\n'

    def _format_event(event_type, payload):
        """Serialize one SSE event to Anthropic-format bytes."""
        line = "data: " + json.dumps(payload, ensure_ascii=False)
        if event_type:
            return f"event: {event_type}\n{line}\n\n".encode("utf-8")
        return f"{line}\n\n".encode("utf-8")

    def _as_int(v):
        try:
            return int(v or 0)
        except (TypeError, ValueError):
            return 0

    def _process_event_block(block_bytes):
        """Parse one SSE event block and yield one or more re-formatted event
        bytestrings. Most events yield exactly one output; text_delta events
        may be split into smaller pieces when SMOOTH_STREAM is on."""
        block = block_bytes.decode("utf-8", errors="replace")
        # An event block may contain multiple lines: `event:`, `data:`, comments.
        # We only care about `data:` lines from upstream (SAP omits `event:`).
        data_line = None
        for line in block.split("\n"):
            line = line.rstrip("\r")
            if line.startswith("data: "):
                data_line = line
                break
            if line.startswith("data:"):
                data_line = "data: " + line[5:].lstrip()
                break
        if data_line is None:
            # Pass through as-is (comments, keep-alives).
            yield (block.rstrip("\r\n") + "\n\n").encode("utf-8")
            return
        try:
            payload = json.loads(data_line[6:])
            event_type = payload.get("type", "") if isinstance(payload, dict) else ""
        except (json.JSONDecodeError, ValueError):
            payload = None
            event_type = ""

        if event_type == "message_start":
            msg = payload.get("message")
            u = msg.get("usage") if isinstance(msg, dict) else None
            u = u if isinstance(u, dict) else {}
            usage["input"] = max(usage["input"], _as_int(u.get("input_tokens")))
            usage["output"] = max(usage["output"], _as_int(u.get("output_tokens")))
            state["started"] = True
        elif event_type == "message_delta":
            u = payload.get("usage")
            u = u if isinstance(u, dict) else {}
            # Anthropic reports cumulative counts in message_delta.
            usage["output"] = max(usage["output"], _as_int(u.get("output_tokens")))
            usage["input"] = max(usage["input"], _as_int(u.get("input_tokens")))
            d = payload.get("delta") or {}
            if isinstance(d, dict) and d.get("stop_reason"):
                state["stop_reason"] = d["stop_reason"]
        elif event_type == "message_stop":
            state["stopped"] = True
        elif event_type == "error":
            err = payload.get("error") or {}
            etype = err.get("type") if isinstance(err, dict) else None
            state["error_type"] = etype or "upstream_error"
            state["status"] = _STREAM_ERROR_STATUS.get(etype, 500)

        # Smooth-stream: split large text_delta events into smaller pieces so
        # the reader sees a typewriter-style trickle instead of Bedrock's
        # 3-6 char bursts. Only text_delta is safe to split; input_json_delta
        # (tool calls) must arrive intact or the client's JSON accumulator
        # sees invalid partial JSON.
        if (SMOOTH_STREAM and payload is not None
                and event_type == "content_block_delta"
                and isinstance(payload.get("delta"), dict)
                and payload["delta"].get("type") == "text_delta"):
            text = payload["delta"].get("text", "")
            if len(text) > SMOOTH_STREAM_CHARS:
                idx = payload.get("index", 0)
                first = True
                for i in range(0, len(text), SMOOTH_STREAM_CHARS):
                    piece = text[i:i + SMOOTH_STREAM_CHARS]
                    if not first and delay_s > 0:
                        time.sleep(delay_s)
                    first = False
                    yield _format_event("content_block_delta", {
                        "type": "content_block_delta",
                        "index": idx,
                        "delta": {"type": "text_delta", "text": piece},
                    })
                return

        if event_type:
            yield f"event: {event_type}\n{data_line}\n\n".encode("utf-8")
        else:
            yield f"{data_line}\n\n".encode("utf-8")
        if event_type == "message_start":
            # Anthropic's API sends a ping right after message_start.
            yield ping_bytes

    def _error_event(message):
        return _format_event("error", {
            "type": "error",
            "error": {"type": "overloaded_error", "message": message},
        })

    try:
        if SSE_INITIAL_PADDING > 0:
            yield b":" + b" " * SSE_INITIAL_PADDING + b"\n\n"
        for chunk in _iter_upstream(sap_resp, SSE_PING_INTERVAL):
            if chunk is _TICK:
                # Before message_start a comment is the only safe keep-alive.
                yield ping_bytes if state["started"] else b": keepalive\n\n"
                continue
            if not chunk:
                continue
            buffer += chunk
            # SSE events are separated by a blank line: "\n\n" (or "\r\n\r\n").
            # Split off every complete event currently in the buffer and flush.
            while True:
                idx = buffer.find(b"\n\n")
                idx_rn = buffer.find(b"\r\n\r\n")
                if idx == -1 and idx_rn == -1:
                    break
                if idx == -1 or (idx_rn != -1 and idx_rn < idx):
                    event_bytes = buffer[:idx_rn]
                    buffer = buffer[idx_rn + 4:]
                else:
                    event_bytes = buffer[:idx]
                    buffer = buffer[idx + 2:]
                if event_bytes.strip():
                    yield from _process_event_block(event_bytes)
        # Flush anything left over (last event without trailing blank line).
        if buffer.strip():
            yield from _process_event_block(buffer)
        if not state["stopped"] and state["status"] is None:
            state["status"], state["error_type"] = 502, "incomplete_stream"
    except GeneratorExit:
        # Client went away (gunicorn closes the generator on write failure).
        if not state["stopped"] and state["status"] is None:
            state["status"], state["error_type"] = 499, "client_closed"
        raise
    except req_lib.exceptions.ChunkedEncodingError as e:
        logger.warning("Upstream stream ended prematurely (ChunkedEncodingError) on %s: %s",
                       deployment_id, e)
        state["status"], state["error_type"] = 502, "upstream_stream_truncated"
        yield _error_event("Upstream stream ended prematurely")
    except req_lib.exceptions.RequestException as e:
        logger.warning("Upstream connection lost during streaming on %s: %s", deployment_id, e)
        state["status"], state["error_type"] = 502, "upstream_connection_lost"
        yield _error_event("Upstream connection lost")
    except Exception:
        logger.exception("Unexpected error while streaming from %s", deployment_id)
        state["status"], state["error_type"] = 500, "proxy_error"
        yield _error_event("Proxy error while streaming")
    finally:
        try:
            sap_resp.close()
        except Exception:
            pass
        _release_deployment(deployment_id)
        duration_ms = int((time.time() - req_start) * 1000) if req_start else 0
        status = state["status"] or 200
        usage_ctx.setdefault("endpoint", "messages")
        usage_ctx["stop_reason"] = state["stop_reason"]
        usage_ctx["error_type"] = state["error_type"]
        log_usage(client_key, deployment_id, usage["input"], usage["output"], status, True,
                  duration_ms, **usage_ctx)


# ---------------------------------------------------------------------------
# Request body adaptation
# ---------------------------------------------------------------------------

def _strip_cache_control(obj):
    """Strip cache_control fields from nested dicts/lists (iterative — no recursion limit).

    SAP AI Core / Bedrock does not support Anthropic's prompt caching extensions.
    """
    stack = [obj]
    while stack:
        cur = stack.pop()
        if isinstance(cur, dict):
            cur.pop("cache_control", None)
            stack.extend(v for v in cur.values() if isinstance(v, (dict, list)))
        elif isinstance(cur, list):
            stack.extend(v for v in cur if isinstance(v, (dict, list)))


def adapt_body(body):
    """Adapt Anthropic request body to SAP AI Core compatible format.

    Returns (body, is_stream, model). Modifies body dict in place.
    `model` is the original request's "model" field (or None) — kept for the
    caller to use as a routing hint; SAP AI Core does not accept this field
    so it's removed from the body itself.
    """
    if "anthropic_version" not in body:
        body["anthropic_version"] = "bedrock-2023-05-31"

    model = body.pop("model", None)
    if model is not None and not isinstance(model, str):
        model = str(model)
    is_stream = body.pop("stream", False) is True
    body.pop("context_management", None)
    body.pop("thinking", None)
    body.pop("output_config", None)
    # `metadata` (e.g. {"user_id": "..."}) is Anthropic-native and not accepted
    # by Bedrock; Bedrock returns a misleading
    # "role 'system' is not supported on this model" 400 when it's present.
    body.pop("metadata", None)

    for key in ("system", "messages", "tools"):
        if key in body:
            _strip_cache_control(body[key])

    # Bedrock's Claude models reject messages with role="system" — only the
    # top-level `system` field is allowed. Claude Code occasionally sends
    # extra system-role messages (e.g. dynamic agent-type descriptions) in
    # the messages array, which triggers a "role 'system' is not supported
    # on this model" 400. Merge them into the top-level `system` field.
    messages = body.get("messages")
    if isinstance(messages, list):
        kept, extracted_system_blocks = [], []
        for m in messages:
            if isinstance(m, dict) and m.get("role") == "system":
                content = m.get("content")
                if isinstance(content, str):
                    if content:
                        extracted_system_blocks.append({"type": "text", "text": content})
                elif isinstance(content, list):
                    for c in content:
                        if isinstance(c, dict) and c.get("type") == "text" and c.get("text"):
                            extracted_system_blocks.append({"type": "text", "text": c["text"]})
            else:
                kept.append(m)
        if extracted_system_blocks:
            body["messages"] = kept
            existing = body.get("system")
            if isinstance(existing, list):
                existing.extend(extracted_system_blocks)
            elif isinstance(existing, str) and existing:
                body["system"] = [{"type": "text", "text": existing}] + extracted_system_blocks
            else:
                body["system"] = extracted_system_blocks

    if "tools" in body:
        tools = body["tools"] if isinstance(body["tools"], list) else []
        body["tools"] = [t for t in tools
                         if isinstance(t, dict) and t.get("type", "custom") == "custom"]
        if not body["tools"]:
            del body["tools"]
            body.pop("tool_choice", None)

    return body, is_stream, model
