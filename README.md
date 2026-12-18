# SAP AI Core Proxy for Anthropic Messages API

A lightweight reverse proxy that translates the standard **Anthropic Messages API** (`/v1/messages`) into SAP AI Core deployment calls, with automatic OAuth2 token management.

This allows tools like **Claude Code**, the **Anthropic Python/TypeScript SDK**, and any client speaking the Anthropic Messages API to work seamlessly with Claude models deployed on SAP AI Core.

```
Client (Claude Code / SDK)
  │  POST /v1/messages
  ▼
[Proxy]  ── OAuth2 ──▶  SAP XSUAA
  │
  │  POST /v2/inference/deployments/{id}/invoke[-with-response-stream]
  ▼
SAP AI Core (Claude model)
```

## Features

- **Streaming support** — uses SAP AI Core's `/invoke-with-response-stream` endpoint and converts Bedrock SSE format to standard Anthropic SSE format (`event:` + `data:` lines)
- **Non-streaming support** — uses `/invoke` endpoint, returns full JSON response
- **Auto OAuth2 token management** — background thread refreshes tokens before expiry with exponential backoff on failure
- **Request adaptation** — automatically handles field differences between Anthropic API and SAP AI Core (removes `model`, `stream`, `context_management`; adds `anthropic_version`)
- **Built-in tool filtering** — strips Anthropic server-side tools (`web_search`, `text_editor`, etc.) that SAP AI Core doesn't support
- **401 auto-retry** — transparently refreshes token and retries on authentication failure
- **Least-connections load balancing** — distributes requests across multiple SAP AI Core deployments, routing each request to the deployment with the fewest active connections; ideal for concurrent subagent workloads. Configure via comma-separated `SAP_DEPLOYMENT_ID`
- **Model-aware routing (optional)** — when separate `SAP_DEPLOYMENT_ID_OPUS` / `_SONNET` / `_HAIKU` env vars (or a per-model dict in the config file) are configured, the proxy inspects the client's `model` string for `opus`/`sonnet`/`haiku` and routes to the matching pool, falling back to the full pool for unknown models. With only the legacy `SAP_DEPLOYMENT_ID` set, behavior is unchanged: the request's `model` field is ignored.
- **API key authentication** — optional client API key validation via env var, config file, or database; disabled when no keys configured (backward compatible, or set `REQUIRE_AUTH=true`). Keys are never stored in plaintext. Per-request lookup uses a keyed HMAC digest (microseconds), so invalid keys can't be used to exhaust CPU; failed attempts are rate-limited per client IP. If the key database can't be read, auth fails closed.
- **Config file support** — settings can be provided via `/etc/aicore-proxy/config.json` (volume-mounted), with env vars taking priority; `api_keys` field is hot-reloaded every 60s
- **Usage statistics** — optional per-key request and token usage tracking with SQLite (enable via `ENABLE_STATS=true`). Each row records model, endpoint, real outcome status (stream completion / client disconnect / upstream error), stop reason, client IP, user agent and request id; the log stores only the key's hash and display prefix, not the raw key
- **Structured access log** — one timestamped line per request on stdout (`req=… model=… status=… in=… out=… dur=…`), and every response carries a `request-id` header to correlate with it
- **Admin API** — manage API keys and query usage stats via REST endpoints (requires `ENABLE_STATS=true` **and** a configured `ADMIN_TOKEN`)
- **Health check & stats endpoints** — `GET /health` for Docker healthcheck (unauthenticated callers only see `status`/`has_token`; send a client key or admin token for details), `GET /stats` for deployment active connections (requires a key)
- **Live models catalog** — `GET /v1/models` (also `/models`) and `GET /v1/models/{id}` return Anthropic's Models API shape plus OpenAI-compatible fields, so both kinds of apps can discover models. The list is built by calling SAP AI Core's `GET /v2/lm/deployments` and reading each RUNNING deployment's `details.resources.backend_details.model` — no hard-coded catalog. Results are cached for 60s (tunable via `MODELS_CACHE_TTL`)
- **Token counting** — `POST /v1/messages/count_tokens` implements Anthropic's standard [Token Count API](https://platform.claude.com/docs/en/api/messages/count_tokens) shape (`{"input_tokens": <n>}`). SAP has no native pre-invocation counter, so each call issues a `max_tokens=1` upstream probe (cost: 1 output token per call)

## Quick Start

### 1. Prerequisites

- A running Claude model deployment on SAP AI Core
- SAP AI Core service key credentials (client ID, client secret, auth URL, API URL)
- Docker

### 2. Get SAP AI Core Credentials

The credentials come from a **service key** of your SAP AI Core instance on BTP:

1. Go to **BTP Cockpit** → your subaccount → **Instances and Subscriptions**
2. Find your **AI Core** service instance → click **Create Service Key** (or view an existing one)
3. The service key JSON contains the values you need:

| Service Key Field | Environment Variable |
|---|---|
| `clientid` | `SAP_CLIENT_ID` |
| `clientsecret` | `SAP_CLIENT_SECRET` |
| `url` | `SAP_AUTH_URL` |
| `serviceurls.AI_API_URL` | `SAP_AI_API_URL` |

### 3. Find Your Deployment ID

The `SAP_DEPLOYMENT_ID` identifies which model deployment to route requests to. You can list all deployments via the SAP AI Core API:

```bash
# Get an OAuth token
TOKEN=$(curl -s -X POST "$SAP_AUTH_URL/oauth/token" \
  -u "$SAP_CLIENT_ID:$SAP_CLIENT_SECRET" \
  -d "grant_type=client_credentials" | python3 -c "import sys,json; print(json.load(sys.stdin)['access_token'])")

# List all deployments
curl -s "$SAP_AI_API_URL/v2/lm/deployments" \
  -H "Authorization: Bearer $TOKEN" \
  -H "AI-Resource-Group: $SAP_RESOURCE_GROUP" | python3 -m json.tool
```

Look for the deployment with the desired model (e.g. `anthropic--claude-4.6-opus`) and `"status": "RUNNING"`, then copy its `id` field.

### 4. Configure

```bash
cp docker-compose.example.yml docker-compose.yml
```

Edit `docker-compose.yml` and fill in your SAP AI Core credentials:

| Variable | Description |
|---|---|
| `SAP_CLIENT_ID` | OAuth2 client ID from service key |
| `SAP_CLIENT_SECRET` | OAuth2 client secret from service key |
| `SAP_AUTH_URL` | XSUAA token endpoint base URL |
| `SAP_AI_API_URL` | SAP AI Core API base URL |
| `SAP_DEPLOYMENT_ID` | Deployment ID(s), comma-separated for load balancing |
| `SAP_DEPLOYMENT_ID_OPUS` / `_SONNET` / `_HAIKU` | Optional. Per-model deployment pools — when any is set, the proxy routes based on the client's `model` field (opus/sonnet/haiku keyword) instead of round-robining across `SAP_DEPLOYMENT_ID`. Unknown models fall back to `SAP_DEPLOYMENT_ID`. |
| `SAP_RESOURCE_GROUP` | Resource group (default: `default`) |
| `VERBOSE` | Enable detailed request/response debug logging (default: `false`). **Logs prompt content** (clipped to ~8 KB per field); credentials headers are redacted. Leave off in production. |
| `API_KEYS` | Optional: comma-separated API keys for client authentication. Values are hashed in memory and never persisted in plaintext. |
| `ENABLE_STATS` | Optional: enable per-key usage tracking with SQLite (default: `false`) |
| `ADMIN_TOKEN` | Required to use `/admin/*` endpoints. If unset, the admin API is disabled and returns 403. Use a long random value. |
| `REQUIRE_AUTH` | Optional: `true` = reject all requests when no API keys are configured (fail closed) instead of running as an open proxy (default: `false`) |
| `AUTH_FAIL_LIMIT` / `AUTH_FAIL_WINDOW` | Failed-auth attempts allowed per client IP per window (seconds) before invalid keys get `429` (default: `20` / `60`). `AUTH_FAIL_LIMIT=0` disables. Valid keys are never blocked. |
| `MAX_REQUEST_BODY_MB` | Maximum request body size; larger bodies get `413` (default: `32`, same as Anthropic) |
| `SSE_PING_INTERVAL` | Seconds of upstream silence before a keep-alive `ping` event is sent on a stream (default: `10`, `0` = off) |
| `SSE_INITIAL_PADDING` | Bytes of SSE comment padding sent at the start of each stream to push past buffering middleboxes (default: `0`; try `4096` if streaming arrives all at once on a corporate network) |
| `STATS_RETENTION_DAYS` | Delete `usage_log` rows older than N days (default: `0` = keep forever) |
| `LOG_LEVEL` | `DEBUG` / `INFO` / `WARNING` … (default: `INFO`, or `DEBUG` when `VERBOSE=true`) |

All settings can also be provided via a config file (see below).

### Config File (Optional)

Mount a directory to `/etc/aicore-proxy` and create `config.json`:

```bash
mkdir -p ./aicore-proxy
cat > ./aicore-proxy/config.json << 'EOF'
{
  "sap_client_id": "sb-xxx",
  "sap_client_secret": "xxx",
  "sap_auth_url": "https://...",
  "sap_ai_api_url": "https://...",
  "sap_deployment_id": "id1,id2",
  "//": "Or, for model-aware routing, replace the line above with a dict:",
  "//example": "\"sap_deployment_id\": {\"opus\": [\"opus-id-1\"], \"sonnet\": [\"sonnet-id-1\"], \"haiku\": [\"haiku-id-1\"]}",
  "api_keys": ["sk-key1", "sk-key2"],
  "enable_stats": true,
  "admin_token": "<long-random-string>",
  "require_auth": true
}
EOF
```

Every env var in the table above has a lowercase config-file equivalent (`SSE_PING_INTERVAL` → `sse_ping_interval`, …); see `config.example.json`. Keep this file readable only by the container user — it holds the SAP client secret.

- **Env vars take priority** over config file values
- The `api_keys` field is **hot-reloaded** every 60s — change keys without restarting
- All fields are optional — only override what you need

### 5. Run

```bash
docker compose up -d
```

The proxy listens on port **6655**.

### 6. Use with Claude Code

```bash
# Set the API base URL to point to your proxy
export ANTHROPIC_BASE_URL=http://localhost:6655
export ANTHROPIC_API_KEY=dummy  # any value if auth is disabled; otherwise a configured key

claude
```

### 7. Use with Anthropic SDK

```python
import anthropic

client = anthropic.Anthropic(
    base_url="http://localhost:6655",
    api_key="dummy",  # a configured proxy key when API key auth is enabled
)

# Non-streaming
message = client.messages.create(
    model="claude-sonnet-4-20250514",  # model field is ignored, deployment ID determines the model
    max_tokens=1024,
    messages=[{"role": "user", "content": "Hello!"}],
)

# Streaming
with client.messages.stream(
    model="claude-sonnet-4-20250514",
    max_tokens=1024,
    messages=[{"role": "user", "content": "Hello!"}],
) as stream:
    for text in stream.text_stream:
        print(text, end="", flush=True)
```

## Additional Anthropic API endpoints

Beyond `/v1/messages`, two more standard Anthropic endpoints are proxied so existing clients and SDKs work without special-casing this proxy. Both are auth-gated the same way as `/v1/messages` — if `API_KEYS` is set, missing/invalid keys return `401` with the same `{"type":"error","error":{...}}` shape.

### `GET /v1/models` (also `/models`) — list available models

Lists the models this proxy can actually reach. The list comes from SAP AI Core's `GET /v2/lm/deployments`: the proxy reads `details.resources.backend_details.model.{name,version}` from each **RUNNING** deployment that is configured in `SAP_DEPLOYMENT_ID*`. Other deployments in the same resource group (GPT, Gemini, embeddings, orchestration, …) can't be reached through `/v1/messages` and are left out; set `MODELS_ALL_DEPLOYMENTS=true` to list every RUNNING deployment anyway. Duplicates (same model in several deployments) collapse to one entry with the newest `createdAt`.

**Compatible with both Anthropic and OpenAI clients.** The response follows the [Anthropic Models API](https://platform.claude.com/docs/en/api/models/list) (`type/id/display_name/created_at/max_input_tokens/max_tokens/capabilities`, plus `first_id`, `last_id`, `has_more`). It also includes the [OpenAI `/v1/models`](https://platform.openai.com/docs/api-reference/models/list) fields (`"object": "list"` at the top, and `object`, `created` as Unix seconds, `owned_by` on each entry). Each kind of client ignores the other's fields.
- The same endpoint is served at `/v1/models`, `/models`, and both with a trailing slash. That covers apps whose base URL has `/v1` and apps whose base URL doesn't.
- Auth works with either `x-api-key: <key>` or `Authorization: Bearer <key>`.
- All models come back in one page by default. Anthropic-style `?limit=1..1000` and `?after_id` / `?before_id` cursor pagination still work.
- `GET /v1/models/<model_id>` (or `/models/<model_id>`) returns one entry, or 404 if it isn't deployed.

```bash
curl http://localhost:6655/v1/models -H "x-api-key: $KEY"
curl http://localhost:6655/models -H "Authorization: Bearer $KEY"
curl http://localhost:6655/v1/models/claude-opus-5-5 -H "x-api-key: $KEY"
```

```json
{"object": "list", "data": [{"id": "claude-opus-5-5", "object": "model", "created": 1797597777,
  "owned_by": "anthropic", "type": "model", "display_name": "Claude Opus 5.5",
  "created_at": "2026-12-18T12:42:57Z", "max_input_tokens": 1000000, "max_tokens": 128000,
  "capabilities": {"…": "…"}}], "has_more": false, "first_id": "claude-opus-5-5", "last_id": "claude-opus-5-5"}
```

**Third-party apps**: this proxy speaks the **Anthropic Messages API** (`/v1/messages`), not OpenAI's `/v1/chat/completions`. In apps such as Cherry Studio, Chatbox, LobeChat or Open WebUI, add it as an **Anthropic / Claude** provider: base URL `https://your-proxy` (or `https://your-proxy/v1`, depending on the app) and your proxy key. Model discovery uses `/v1/models` or `/models`, and both work.

**Naming**: SAP names like `anthropic--claude-5.5-opus` are normalized to the public Anthropic IDs (`claude-opus-5-5`), so clients can send them straight into `/v1/messages`. The dotted version is moved after the family and dashed. SAP `version` values such as `1`, `001` or `latest` are deployment revisions and are dropped; only date snapshots are appended (`claude-haiku-4-5-20251001`). In model-aware routing mode, any ID containing `opus` / `sonnet` / `haiku` routes to that pool.

**Caching**: results are cached for 60s to avoid hammering the deployments endpoint. Tune with `MODELS_CACHE_TTL=<seconds>`. To force a refetch right after adding or removing a deployment in SAP, call `POST /admin/models/refresh` (see [Admin API](#admin-api)).

**Fallback**: if the SAP fetch fails on a cold cache, the proxy serves a small built-in list of well-known Claude IDs so `/v1/models` still works during an upstream outage. Set `MODELS_STATIC_FALLBACK=false` to make failures visible (returns an empty list instead). `GET /health?verbose=1` includes a `models_cache` block showing `source: "sap"` vs `"fallback"` and the last error, if any.

### `POST /v1/messages/count_tokens` — pre-flight token counting

Standard [Anthropic Token Count API](https://platform.claude.com/docs/en/api/messages/count_tokens) — accepts the same request shape as `/v1/messages` (`messages`, `system`, `tools`, `model`) and returns `{"input_tokens": <n>}` for how many input tokens the prompt would use.

```bash
curl -X POST http://localhost:6655/v1/messages/count_tokens \
     -H "x-api-key: $KEY" -H "Content-Type: application/json" \
     -d '{"model":"claude-opus-5-5","messages":[{"role":"user","content":"Hello, world"}]}'
# {"input_tokens": 12}
```

**Implementation note**: SAP AI Core / Bedrock does not expose a native pre-invocation token counter. The proxy issues a `max_tokens=1` upstream call and reads `usage.input_tokens` from the response, so **each `count_tokens` call costs 1 output token** on the underlying deployment. That's cheap (typically <$0.0001) but not free — each probe is logged in `/admin/usage` with `endpoint = "count_tokens"`, so it can be told apart from real traffic (`?group_by=endpoint`).

Client-supplied `max_tokens`, `stream`, `temperature`, etc. are ignored: count_tokens has no generation semantics. Upstream errors (invalid `model`, tool schema issues, etc.) are surfaced verbatim with their original status code, so a 400 here means the same request would 400 against `/v1/messages` too — handy for validating a prompt before spending on a real call.

## API Key Authentication

When `API_KEYS` is set (env var or config file), clients must provide a valid key:

```bash
export ANTHROPIC_BASE_URL=http://localhost:6655
export ANTHROPIC_API_KEY=sk-key1  # must match a configured key

claude
```

Keys can be provided via `x-api-key` header or `Authorization: Bearer <key>` header. Auth applies to `/v1/messages`, `/v1/messages/count_tokens`, `/v1/models*` and `/stats`; `/health` is public but only returns `status` / `has_token` without a key.

If no keys are configured, auth is disabled (backward compatible). Set `REQUIRE_AUTH=true` to reject all requests instead — recommended for any proxy reachable from the internet.

**How keys are checked**

- Keys from all three sources (env, config file, DB) are merged and refreshed every 60s.
- Each request's key is looked up by an HMAC-SHA256 digest, which takes microseconds, so a flood of bogus keys can't monopolise the (single, gevent) worker. The stable identifier shown in the admin API and usage log (`key_hash`) is a PBKDF2-SHA256 hash computed only at key creation.
- Use high-entropy keys: server-generated keys (`POST /admin/keys`) are `sk-` + 256 random bits, and custom keys passed to the admin API must be at least 32 characters.
- **Fail closed**: if stats are enabled and the key DB has never been readable since startup, every request is rejected. A later read error keeps the last known key set.
- **Brute-force limit**: after `AUTH_FAIL_LIMIT` (20) failures within `AUTH_FAIL_WINDOW` (60s) from one client IP, invalid keys get `429` with `Retry-After`. Valid keys are still accepted, so other users behind the same NAT aren't locked out. Admin-token failures are counted in a separate, stricter bucket: over the limit, every `/admin/*` request from that IP is refused. Counters are in memory, per worker.
- **Client IP**: `CF-Connecting-IP` / `X-Forwarded-For` are honoured only when the direct peer is a loopback or private address (cloudflared, nginx, the docker bridge). If the proxy is exposed directly, the socket address is used, so the headers can't be spoofed.

**Errors** use Anthropic's error shape (`{"type":"error","error":{"type":…,"message":…}}`): `401 authentication_error`, `429 rate_limit_error`, `413 request_too_large` (body over `MAX_REQUEST_BODY_MB`), `400 invalid_request_error` (malformed JSON), `502/504` (SAP unreachable/timeout). Upstream SAP errors are passed through with their original status. Every response carries a `request-id` header.

## Usage Statistics

Enable with `ENABLE_STATS=true` to track per-key request counts and token usage in SQLite (`/etc/aicore-proxy/proxy.db`, override with `DB_PATH`). The DB never stores plaintext keys: `api_keys` holds the PBKDF2 `key_hash`, the HMAC lookup digest `key_fast`, and a masked `key_prefix` (at most 12 characters and never more than a third of the key).

Each request — including failed auth, upstream errors and `count_tokens` probes — adds one `usage_log` row:

| Column | Meaning |
|---|---|
| `timestamp` | UTC |
| `key_hash`, `key_prefix` | caller identity (`invalid-key` for failed auth; `anonymous` when auth is off and no key was sent) |
| `endpoint` | `messages` or `count_tokens` |
| `model` | the `model` the client requested |
| `deployment_id` | SAP deployment that served it |
| `stream` | streaming or not |
| `status_code`, `error_type` | outcome (see below) |
| `stop_reason` | `end_turn`, `max_tokens`, `tool_use`, … |
| `input_tokens`, `output_tokens`, `duration_ms` | usage and wall time |
| `client_ip`, `user_agent`, `request_id` | for tracing; `request_id` matches the `request-id` response header and the access-log line |

Old rows are kept forever unless `STATS_RETENTION_DAYS` is set.

Independently of `ENABLE_STATS`, the proxy writes one access-log line per request to stdout, e.g.

```
2026-12-19 01:28:38+0800 INFO [proxy] req=req_f5bb… messages model=claude-haiku-4-5 stream=True status=200 dep=d47b… in=17 out=14 dur=2129ms key=dev-team#02e8a421 ip=203.0.113.9 stop=end_turn
```

Keys appear in the log only as `name#<first 8 hex chars of key_hash>`, never as key characters. Set `LOG_LEVEL=WARNING` to keep only problems.

### Admin API

Every `/admin/*` route requires `ADMIN_TOKEN` and rejects the request otherwise. Send it either as an `X-Admin-Token` header or as `Authorization: Bearer <ADMIN_TOKEN>`.

```bash
export ADMIN=$ADMIN_TOKEN

# Create a key — the plaintext is returned EXACTLY ONCE, store it now.
curl -X POST http://localhost:6655/admin/keys \
     -H "X-Admin-Token: $ADMIN" -H "Content-Type: application/json" \
     -d '{"name": "dev-team"}'
# {"key":"sk-...","key_hash":"...","key_prefix":"sk-abcdefgh…","name":"dev-team",
#  "warning":"Store this key now — it will not be shown again."}

# Custom keys (e.g. migrating an existing one): add "key": "<at least 32 chars>".

# List keys — only masked prefixes are returned, never the raw key.
# `fast_lookup: false` = a legacy key that hasn't been used since the upgrade (see below).
curl -H "X-Admin-Token: $ADMIN" http://localhost:6655/admin/keys

# Revoke a key — pass its key_hash (preferred) or the raw key (hashed locally).
curl -X DELETE -H "X-Admin-Token: $ADMIN" \
     http://localhost:6655/admin/keys/<key_hash-or-raw-key>

# Usage summary — filter by key hash / raw key (hashed server-side) / model / time range.
# group_by accepts a comma-separated list of: day, hour, model, deployment, endpoint, status
# (results are always also split by key). Each row has requests, errors, tokens, avg duration.
curl -H "X-Admin-Token: $ADMIN" http://localhost:6655/admin/usage
curl -H "X-Admin-Token: $ADMIN" "http://localhost:6655/admin/usage?key_hash=<hash>&days=7"
curl -H "X-Admin-Token: $ADMIN" "http://localhost:6655/admin/usage?key=sk-key1&days=7"
curl -H "X-Admin-Token: $ADMIN" "http://localhost:6655/admin/usage?group_by=day,model"
curl -H "X-Admin-Token: $ADMIN" "http://localhost:6655/admin/usage?group_by=status&days=1"

# Force-refetch the /v1/models catalog from SAP (bypasses the 60s TTL cache).
# Useful right after adding or removing a deployment in SAP AI Core.
curl -X POST -H "X-Admin-Token: $ADMIN" http://localhost:6655/admin/models/refresh

# Health (public: status only) and stats (client key or admin token required).
curl http://localhost:6655/health
curl -H "x-api-key: $KEY" "http://localhost:6655/health?verbose=1"
curl -H "x-api-key: $KEY" http://localhost:6655/stats
```

**Status codes in `usage_log`**: non-streaming rows carry the HTTP status returned to the client. Streaming rows record the stream's real outcome: `200` completed (`message_stop` seen), `499` client disconnected, `502` upstream stream broke or ended early, and upstream `error` events map to `529` / `429` / `500` etc. `error_type` holds the detail; failed authentication attempts are recorded as `401` with key prefix `invalid-key`.

**Time zone**: timestamps are stored in UTC; `group_by=day|hour` buckets use the container's local time zone, so mount `/etc/localtime` (as in `docker-compose.example.yml`) or set `TZ`.

### Upgrading from a previous version

Older proxy versions stored API keys and per-request logs in plaintext. On first boot, the proxy detects the old schema, rehashes every stored key into `key_hash` + `key_prefix`, drops the plaintext columns, and `VACUUM`s the DB so the old pages are reclaimed. **The plaintext of DB-managed keys is unrecoverable after this migration** — clients continue to work (they still send the same plaintext key; the proxy hashes it on each request), but the admin API can only display prefixes going forward. If you lost track of a key, revoke it via `DELETE /admin/keys/<key_hash>` and issue a new one.

### Upgrading to the v3 schema

On boot, new `usage_log` columns (model, endpoint, …) and `api_keys.key_fast` are added in place; existing rows are kept. Existing DB-managed keys keep working: the first request with each one is verified with the old PBKDF2 hash (about 0.1–2 s, done off the event loop with at most two running at a time), and its fast lookup digest is filled in automatically, so `GET /admin/keys` shows `fast_lookup: true` afterwards. Legacy keys shorter than 32 characters never get a stored fast digest: they stay on the slow path (cached in memory) — rotate them to server-generated keys.

Behaviour changes in this version:
- `GET /stats` now requires a client key or the admin token.
- `GET /health` returns only `status` / `has_token` to anonymous callers. Docker healthchecks are unaffected.
- Streaming rows that used to be recorded as `200` regardless of outcome now record `499` / `502` / upstream error status.
- `GET /admin/usage?group_by=day` now buckets by local time instead of UTC, and every row gains an `errors` count.

## Troubleshooting: streaming arrives all at once (e.g. PowerShell on Windows)

The proxy flushes each SSE event as soon as it arrives from SAP and sends `Cache-Control: no-cache, no-transform` + `X-Accel-Buffering: no`. If a client still receives the whole reply at once:

- **`Invoke-RestMethod` / `Invoke-WebRequest` never stream** — they read the whole response before returning. Use `curl.exe -N …` (ships with Windows 10+), the Anthropic SDK, or .NET `HttpClient` with `HttpCompletionOption.ResponseHeadersRead`:

  ```powershell
  curl.exe -N https://your-proxy/v1/messages -H "x-api-key: $env:KEY" -H "content-type: application/json" `
    -d '{"model":"claude-haiku-4-5","max_tokens":200,"stream":true,"messages":[{"role":"user","content":"hi"}]}'
  ```

- **Corporate HTTPS inspection / antivirus web shields** (common on managed Windows machines) may buffer `text/event-stream` responses. Set `SSE_INITIAL_PADDING=4096` so the first bytes exceed their buffer, and keep `SSE_PING_INTERVAL` enabled.
- Compare with the same request on another network/machine to tell client-side buffering from proxy-side issues; the `request-id` response header matches the proxy's access-log line.

## Build from Source

```bash
docker build -t aicore-proxy .
```

Dependencies are pinned in `requirements.txt`. CI runs the test suite on every push and pull request; images are pushed only from `master`, tagged `latest` and `sha-<commit>` (pin the latter for reproducible deploys).

### Running the tests

```bash
pip install -r requirements.txt pytest
python -m pytest -q
```

## Limitations

- **No web search** — Anthropic's built-in server-side tools (`web_search`, `text_editor`) are not supported by SAP AI Core / Bedrock. The proxy silently filters them out.
- **No failover** — if a deployment returns an error, the proxy does not automatically retry on another deployment.
- **Single worker state** — active-connection counts, the brute-force counters and the key cache live in process memory. Run one gunicorn worker (the default; gevent handles concurrency); with several workers each keeps its own counters.
- **No per-key quotas** — usage is recorded but not enforced.

## License

MIT
