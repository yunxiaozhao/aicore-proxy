"""Unit tests for aicore-proxy — load balancing, body adaptation, SSE injection, auth, and stats."""

import json
import sqlite3
import os
import threading
import time
from unittest.mock import patch, MagicMock

# Set required env vars before importing modules
os.environ.setdefault("SAP_CLIENT_ID", "test-id")
os.environ.setdefault("SAP_CLIENT_SECRET", "test-secret")
os.environ.setdefault("SAP_AUTH_URL", "https://auth.example.com")
os.environ.setdefault("SAP_AI_API_URL", "https://api.example.com")
os.environ.setdefault("SAP_DEPLOYMENT_ID", "dep-a,dep-b,dep-c")

import pytest
import config
import proxy
import app as app_module

# Never start the real background token refresher during tests.
proxy._refresh_started = True

_TEST_IDENT = {"key_hash": "h" * 64, "key_prefix": "sk-test", "name": "test", "source": "test"}


# ---------------------------------------------------------------------------
# Least-connections load balancing
# ---------------------------------------------------------------------------

class TestLeastConnections:
    def setup_method(self):
        with proxy._deployment_lock:
            for dep_id in proxy._deployment_active:
                proxy._deployment_active[dep_id] = 0

    def test_picks_least_active(self):
        with proxy._deployment_lock:
            proxy._deployment_active["dep-a"] = 5
            proxy._deployment_active["dep-b"] = 1
            proxy._deployment_active["dep-c"] = 3
        dep = proxy._next_deployment()
        assert dep == "dep-b"
        assert proxy._deployment_active["dep-b"] == 2

    def test_round_robin_on_tie(self):
        dep = proxy._next_deployment()
        assert dep == "dep-a"
        assert proxy._deployment_active["dep-a"] == 1

    def test_release_decrements(self):
        with proxy._deployment_lock:
            proxy._deployment_active["dep-a"] = 3
        proxy._release_deployment("dep-a")
        assert proxy._deployment_active["dep-a"] == 2

    def test_release_floor_zero(self):
        proxy._release_deployment("dep-a")
        assert proxy._deployment_active["dep-a"] == 0

    def test_concurrent_distribution(self):
        deps = [proxy._next_deployment() for _ in range(3)]
        assert sorted(deps) == ["dep-a", "dep-b", "dep-c"]

    def test_concurrent_threads(self):
        results = []

        def acquire_and_release():
            dep = proxy._next_deployment()
            results.append(dep)
            time.sleep(0.01)
            proxy._release_deployment(dep)

        threads = [threading.Thread(target=acquire_and_release) for _ in range(30)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(results) == 30
        for dep_id in proxy._deployment_active:
            assert proxy._deployment_active[dep_id] == 0


# ---------------------------------------------------------------------------
# Model-aware routing
# ---------------------------------------------------------------------------

class TestModelAwareRouting:
    def setup_method(self):
        # Snapshot and patch the per-model config so tests are isolated.
        self._orig_by_model = proxy.DEPLOYMENT_IDS_BY_MODEL
        self._orig_kw = proxy.MODEL_KEYWORDS
        proxy.DEPLOYMENT_IDS_BY_MODEL = {
            "opus": ["dep-a"],
            "sonnet": ["dep-b"],
            "haiku": ["dep-c"],
        }
        with proxy._deployment_lock:
            for dep_id in proxy._deployment_active:
                proxy._deployment_active[dep_id] = 0

    def teardown_method(self):
        proxy.DEPLOYMENT_IDS_BY_MODEL = self._orig_by_model
        with proxy._deployment_lock:
            for dep_id in proxy._deployment_active:
                proxy._deployment_active[dep_id] = 0

    def test_routes_opus(self):
        assert proxy._next_deployment("claude-opus-4-8") == "dep-a"

    def test_routes_sonnet(self):
        assert proxy._next_deployment("claude-sonnet-4-6") == "dep-b"

    def test_routes_haiku(self):
        assert proxy._next_deployment("claude-haiku-4-5-20251001") == "dep-c"

    def test_unknown_model_falls_back_to_full_pool(self):
        # No keyword match → falls back to DEPLOYMENT_IDS (least-active overall).
        dep = proxy._next_deployment("gpt-4")
        assert dep in proxy.DEPLOYMENT_IDS

    def test_no_hint_falls_back_to_full_pool(self):
        dep = proxy._next_deployment(None)
        assert dep in proxy.DEPLOYMENT_IDS

    def test_flat_mode_ignores_hint(self):
        # When no per-model config is set, hint is ignored entirely.
        proxy.DEPLOYMENT_IDS_BY_MODEL = {}
        dep = proxy._next_deployment("claude-opus-4-8")
        assert dep in proxy.DEPLOYMENT_IDS

    def test_empty_pool_falls_back(self):
        proxy.DEPLOYMENT_IDS_BY_MODEL = {"opus": []}
        dep = proxy._next_deployment("claude-opus-4-8")
        assert dep in proxy.DEPLOYMENT_IDS


# ---------------------------------------------------------------------------
# Body adaptation
# ---------------------------------------------------------------------------

class TestAdaptBody:
    def test_strips_model_and_stream(self):
        body = {"model": "claude-3", "stream": True, "messages": []}
        adapted, is_stream, model = proxy.adapt_body(body)
        assert "model" not in adapted
        assert "stream" not in adapted
        assert is_stream is True
        assert model == "claude-3"

    def test_adds_anthropic_version(self):
        body = {"messages": []}
        adapted, _, _ = proxy.adapt_body(body)
        assert adapted["anthropic_version"] == "bedrock-2023-05-31"

    def test_preserves_existing_anthropic_version(self):
        body = {"anthropic_version": "custom-ver", "messages": []}
        adapted, _, _ = proxy.adapt_body(body)
        assert adapted["anthropic_version"] == "custom-ver"

    def test_strips_context_management(self):
        body = {"context_management": {"mode": "auto"}, "messages": []}
        adapted, _, _ = proxy.adapt_body(body)
        assert "context_management" not in adapted

    def test_strips_cache_control(self):
        body = {
            "messages": [
                {"role": "user", "content": [
                    {"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}}
                ]}
            ],
            "system": [{"type": "text", "text": "sys", "cache_control": {"type": "ephemeral"}}],
        }
        adapted, _, _ = proxy.adapt_body(body)
        assert "cache_control" not in adapted["messages"][0]["content"][0]
        assert "cache_control" not in adapted["system"][0]

    def test_filters_builtin_tools(self):
        body = {
            "messages": [],
            "tools": [
                {"name": "my_tool", "description": "custom"},
                {"type": "web_search_20250305", "name": "web_search"},
                {"type": "text_editor_20250124", "name": "text_editor"},
                {"type": "custom", "name": "another_tool", "description": "also custom"},
            ],
            "tool_choice": {"type": "auto"},
        }
        adapted, _, _ = proxy.adapt_body(body)
        assert len(adapted["tools"]) == 2
        assert adapted["tools"][0]["name"] == "my_tool"
        assert adapted["tools"][1]["name"] == "another_tool"

    def test_removes_tools_key_when_all_filtered(self):
        body = {
            "messages": [],
            "tools": [{"type": "web_search_20250305", "name": "web_search"}],
            "tool_choice": {"type": "auto"},
        }
        adapted, _, _ = proxy.adapt_body(body)
        assert "tools" not in adapted
        assert "tool_choice" not in adapted

    def test_default_stream_false(self):
        body = {"messages": []}
        _, is_stream, _ = proxy.adapt_body(body)
        assert is_stream is False

    def test_returns_none_model_when_absent(self):
        body = {"messages": []}
        _, _, model = proxy.adapt_body(body)
        assert model is None


# ---------------------------------------------------------------------------
# SSE event injection
# ---------------------------------------------------------------------------

class TestInjectSSEEvents:
    def _make_mock_resp(self, lines):
        resp = MagicMock()
        # inject_sse_events now uses iter_content with SSE "\n\n" event
        # boundaries — feed one full event (line + blank line) per chunk.
        chunks = [(line + "\n\n").encode("utf-8") for line in lines]
        resp.iter_content.return_value = chunks
        return resp

    def _reset_active(self):
        with proxy._deployment_lock:
            for dep_id in proxy._deployment_active:
                proxy._deployment_active[dep_id] = 0

    def test_injects_event_line(self):
        resp = self._make_mock_resp([
            'data: {"type":"message_start","message":{"id":"msg_1"}}',
        ])
        chunks = list(proxy.inject_sse_events(resp, "dep-a"))
        output = b"".join(chunks).decode("utf-8")
        assert "event: message_start\n" in output
        assert 'data: {"type":"message_start"' in output

    def test_no_event_for_non_typed_data(self):
        resp = self._make_mock_resp(['data: {"key":"value"}'])
        chunks = list(proxy.inject_sse_events(resp, "dep-a"))
        output = b"".join(chunks).decode("utf-8")
        assert "event:" not in output
        assert 'data: {"key":"value"}' in output

    def test_passthrough_non_data_lines(self):
        resp = self._make_mock_resp([": ping"])
        chunks = list(proxy.inject_sse_events(resp, "dep-a"))
        output = b"".join(chunks).decode("utf-8")
        assert ": ping" in output

    def test_skips_blank_lines(self):
        resp = self._make_mock_resp(["", "  "])
        chunks = list(proxy.inject_sse_events(resp, "dep-a"))
        assert chunks == []

    def test_releases_deployment_on_completion(self):
        self._reset_active()
        with proxy._deployment_lock:
            proxy._deployment_active["dep-a"] = 1
        resp = self._make_mock_resp(['data: {"type":"message_stop"}'])
        list(proxy.inject_sse_events(resp, "dep-a"))
        assert proxy._deployment_active["dep-a"] == 0
        resp.close.assert_called_once()

    def test_releases_deployment_on_error(self):
        self._reset_active()
        with proxy._deployment_lock:
            proxy._deployment_active["dep-b"] = 1
        resp = MagicMock()
        resp.iter_content.side_effect = Exception("connection lost")
        try:
            list(proxy.inject_sse_events(resp, "dep-b"))
        except Exception:
            pass
        assert proxy._deployment_active["dep-b"] == 0

    def test_flushes_event_split_across_chunks(self):
        """Bytes belonging to one event can arrive in multiple socket chunks;
        the event must still be emitted as a single, complete SSE block."""
        resp = MagicMock()
        # One logical event split into 3 raw byte chunks (mid-JSON and
        # straddling the "\n\n" boundary).
        resp.iter_content.return_value = [
            b'data: {"type":"content_block_delta"',
            b',"delta":{"text":"hello"}}',
            b'\n\ndata: {"type":"message_stop"}\n\n',
        ]
        chunks = list(proxy.inject_sse_events(resp, "dep-a"))
        output = b"".join(chunks).decode("utf-8")
        # Both events must be present, in order, each with its event: header.
        first = output.index("event: content_block_delta")
        second = output.index("event: message_stop")
        assert first < second
        assert '"text":"hello"' in output

    def test_flushes_trailing_event_without_blank_line(self):
        """If upstream closes without a final blank line, the last buffered
        event must still be flushed rather than silently dropped."""
        resp = MagicMock()
        resp.iter_content.return_value = [
            b'data: {"type":"message_stop"}',   # note: no trailing \n\n
        ]
        chunks = list(proxy.inject_sse_events(resp, "dep-a"))
        output = b"".join(chunks).decode("utf-8")
        assert "event: message_stop" in output

    def test_smooth_stream_splits_text_delta(self):
        """When SMOOTH_STREAM is on, one text_delta is split into multiple
        smaller content_block_delta events preserving index and total text."""
        resp = self._make_mock_resp([
            'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"abcdefgh"}}',
        ])
        with patch.object(proxy, "SMOOTH_STREAM", True), \
             patch.object(proxy, "SMOOTH_STREAM_CHARS", 2), \
             patch.object(proxy, "SMOOTH_STREAM_DELAY_MS", 0):
            chunks = list(proxy.inject_sse_events(resp, "dep-a"))
        output = b"".join(chunks).decode("utf-8")
        # 8 chars / 2 per delta = 4 emitted content_block_delta events.
        assert output.count("event: content_block_delta") == 4
        # Concatenating the emitted texts must equal the original.
        import re
        pieces = re.findall(r'"text":\s*"([^"]*)"', output)
        assert "".join(pieces) == "abcdefgh"
        # Each split retains the original index.
        assert output.count('"index": 0') + output.count('"index":0') == 4

    def test_smooth_stream_leaves_input_json_delta_intact(self):
        """Tool-call JSON deltas must NEVER be split — partial JSON would
        break the client's accumulator."""
        payload = ('data: {"type":"content_block_delta","index":1,'
                   '"delta":{"type":"input_json_delta","partial_json":"{\\"x\\":1}"}}')
        resp = self._make_mock_resp([payload])
        with patch.object(proxy, "SMOOTH_STREAM", True), \
             patch.object(proxy, "SMOOTH_STREAM_CHARS", 2), \
             patch.object(proxy, "SMOOTH_STREAM_DELAY_MS", 0):
            chunks = list(proxy.inject_sse_events(resp, "dep-a"))
        output = b"".join(chunks).decode("utf-8")
        # Exactly one event emitted, with the JSON string intact.
        assert output.count("event: content_block_delta") == 1
        assert '"partial_json":"{\\"x\\":1}"' in output

    def test_accumulates_streaming_tokens(self):
        """SSE events should accumulate input/output token counts."""
        self._reset_active()
        resp = self._make_mock_resp([
            'data: {"type":"message_start","message":{"usage":{"input_tokens":150}}}',
            'data: {"type":"content_block_delta","delta":{"text":"hi"}}',
            'data: {"type":"message_delta","usage":{"output_tokens":42}}',
        ])
        with patch("proxy.log_usage") as mock_log:
            list(proxy.inject_sse_events(resp, "dep-a", "sk-test", time.time()))
            mock_log.assert_called_once()
            args = mock_log.call_args[0]
            assert args[0] == "sk-test"   # client_key
            assert args[2] == 150         # input_tokens
            assert args[3] == 42          # output_tokens


# ---------------------------------------------------------------------------
# Config file loading
# ---------------------------------------------------------------------------

class TestConfigLoading:
    def test_cfg_env_var_priority(self):
        """Env var should take priority over config file."""
        os.environ["SAP_CLIENT_ID"] = "test-id"
        assert config._cfg("SAP_CLIENT_ID", "sap_client_id") == "test-id"

    def test_cfg_default(self):
        """Should return default when neither env var nor config file has the key."""
        assert config._cfg("NONEXISTENT_VAR_12345", "nonexistent", "fallback") == "fallback"

    def test_load_config_file_missing(self):
        """Missing config file should return empty dict."""
        with patch("config._CONFIG_PATH", "/nonexistent/path.json"):
            config._config_last_check = 0
            result = config._load_config_file()
            assert isinstance(result, dict)


# ---------------------------------------------------------------------------
# API Key Authentication
# ---------------------------------------------------------------------------

class TestApiKeyAuth:
    def setup_method(self):
        """Reset key cache before each test."""
        with config._api_keys_lock:
            config._api_key_hashes = set()
            config._api_keys_last_refresh = 0

    def test_no_keys_means_no_auth(self):
        """When no keys are configured, auth should be disabled."""
        with patch.dict(os.environ, {"API_KEYS": ""}, clear=False):
            with patch("config._load_config_file", return_value={}):
                with config._api_keys_lock:
                    config._api_keys_last_refresh = 0
                assert not config.auth_enabled()

    def test_env_var_keys(self):
        with patch.dict(os.environ, {"API_KEYS": "sk-abc,sk-def"}, clear=False):
            with patch("config._load_config_file", return_value={}):
                with config._api_keys_lock:
                    config._api_keys_last_refresh = 0
                assert config.auth_enabled()
                assert config.validate_api_key("sk-abc")
                assert config.validate_api_key("sk-def")
                assert not config.validate_api_key("sk-wrong")

    def test_config_file_keys(self):
        with patch.dict(os.environ, {"API_KEYS": ""}, clear=False):
            with patch("config._load_config_file", return_value={"api_keys": ["sk-from-config"]}):
                with config._api_keys_lock:
                    config._api_keys_last_refresh = 0
                assert config.auth_enabled()
                assert config.validate_api_key("sk-from-config")

    def test_merged_keys(self):
        with patch.dict(os.environ, {"API_KEYS": "sk-env"}, clear=False):
            with patch("config._load_config_file", return_value={"api_keys": ["sk-cfg"]}):
                with config._api_keys_lock:
                    config._api_keys_last_refresh = 0
                assert config.validate_api_key("sk-env")
                assert config.validate_api_key("sk-cfg")

    def test_empty_key_rejected(self):
        assert not config.validate_api_key("")
        assert not config.validate_api_key(None)


# ---------------------------------------------------------------------------
# Flask endpoint tests
# ---------------------------------------------------------------------------

class TestMessagesEndpoint:
    @pytest.fixture
    def client(self):
        app_module.app.config["TESTING"] = True
        with app_module.app.test_client() as c:
            yield c

    def setup_method(self):
        with proxy._deployment_lock:
            for dep_id in proxy._deployment_active:
                proxy._deployment_active[dep_id] = 0
        with config._api_keys_lock:
            config._api_key_hashes = set()
            config._api_keys_last_refresh = 0

    @patch("app.get_token", return_value="fake-token")
    @patch("proxy._api_session")
    @patch("app.auth_enabled", return_value=False)
    def test_non_streaming_success(self, mock_auth, mock_session, mock_token, client):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.content = json.dumps({"type": "message", "content": [], "usage": {"input_tokens": 10, "output_tokens": 5}}).encode()
        mock_resp.headers = {"Content-Type": "application/json"}
        mock_session.post.return_value = mock_resp

        resp = client.post("/v1/messages", json={
            "model": "claude-3", "max_tokens": 10,
            "messages": [{"role": "user", "content": "hi"}],
        })
        assert resp.status_code == 200
        for dep_id in proxy._deployment_active:
            assert proxy._deployment_active[dep_id] == 0

    @patch("app.get_token", return_value=None)
    @patch("app.auth_enabled", return_value=False)
    def test_no_token_returns_503(self, mock_auth, mock_token, client):
        resp = client.post("/v1/messages", json={"messages": []})
        assert resp.status_code == 503

    @patch("app.auth_enabled", return_value=False)
    def test_invalid_body_returns_400(self, mock_auth, client):
        with patch("app.get_token", return_value="fake"):
            resp = client.post("/v1/messages", data="not json",
                               content_type="application/json")
            assert resp.status_code == 400

    @patch("app.auth_enabled", return_value=True)
    @patch("app.authenticate_api_key", return_value=None)
    def test_auth_rejects_invalid_key(self, mock_validate, mock_auth, client):
        resp = client.post("/v1/messages", json={"messages": []},
                           headers={"x-api-key": "bad-key"})
        assert resp.status_code == 401

    @patch("app.get_token", return_value="fake-token")
    @patch("proxy._api_session")
    @patch("app.auth_enabled", return_value=True)
    @patch("app.authenticate_api_key", return_value=_TEST_IDENT)
    def test_auth_accepts_valid_key(self, mock_validate, mock_auth, mock_session, mock_token, client):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.content = json.dumps({"type": "message", "content": []}).encode()
        mock_resp.headers = {"Content-Type": "application/json"}
        mock_session.post.return_value = mock_resp

        resp = client.post("/v1/messages", json={
            "model": "claude-3", "max_tokens": 10,
            "messages": [{"role": "user", "content": "hi"}],
        }, headers={"x-api-key": "sk-valid"})
        assert resp.status_code == 200

    @patch("app.get_token", return_value="fake-token")
    @patch("proxy._api_session")
    @patch("app.auth_enabled", return_value=True)
    @patch("app.authenticate_api_key", return_value=_TEST_IDENT)
    def test_auth_via_bearer_header(self, mock_validate, mock_auth, mock_session, mock_token, client):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.content = json.dumps({"type": "message", "content": []}).encode()
        mock_resp.headers = {"Content-Type": "application/json"}
        mock_session.post.return_value = mock_resp

        resp = client.post("/v1/messages", json={
            "model": "claude-3", "max_tokens": 10,
            "messages": [{"role": "user", "content": "hi"}],
        }, headers={"Authorization": "Bearer sk-valid"})
        assert resp.status_code == 200


class TestHealthEndpoint:
    @pytest.fixture
    def client(self):
        app_module.app.config["TESTING"] = True
        with app_module.app.test_client() as c:
            yield c

    def test_health_returns_ok(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["status"] == "ok"
        assert data["deployments"] == 3
        assert "stats_enabled" in data
        assert "auth_enabled" in data
        # Non-verbose response must NOT leak deployment-level detail — that's
        # what ?verbose=1 is for.
        assert "deployments_active" not in data
        assert "models_cache" not in data

    def test_health_verbose_exposes_diagnostics(self, client):
        _reset_models_cache()
        with models_module._cache_lock:
            models_module._cache["models"] = [models_module._enrich("claude-opus-5-5")]
            models_module._cache["fetched_at"] = time.time()
            models_module._cache["source"] = "sap"
        resp = client.get("/health?verbose=1")
        assert resp.status_code == 200
        data = resp.get_json()
        assert "deployments_active" in data
        assert "resource_group" in data
        assert "models_cache" in data
        assert data["models_cache"]["source"] in ("sap", "fallback", "none")


class TestStatsEndpoint:
    @pytest.fixture
    def client(self):
        app_module.app.config["TESTING"] = True
        with app_module.app.test_client() as c:
            yield c

    def test_stats_returns_active_counts(self, client):
        resp = client.get("/stats")
        assert resp.status_code == 200
        data = resp.get_json()
        assert "deployments_active" in data
        assert "dep-a" in data["deployments_active"]


# ---------------------------------------------------------------------------
# Models module — SAP-derived catalog with cache + fallback
# ---------------------------------------------------------------------------

import models as models_module


def _fake_sap_deployments(*model_specs):
    """Build a mock GET /v2/lm/deployments payload.

    Each spec is (raw_model_name, version, status, created_at[, deployment_id]).
    Version and created_at may be None.
    """
    resources = []
    for spec in model_specs:
        name, version, status, created_at = spec[:4]
        dep_id = spec[4] if len(spec) > 4 else f"dep-{name}"
        model_block = {"name": name}
        if version:
            model_block["version"] = version
        resources.append({
            "id": dep_id,
            "status": status,
            "createdAt": created_at,
            "details": {
                "resources": {"backend_details": {"model": model_block}},
            },
        })
    return {"count": len(resources), "resources": resources}


@pytest.fixture(autouse=True)
def _list_all_fake_deployments():
    """Most fakes use deployment ids that aren't in SAP_DEPLOYMENT_ID; tests
    for the configured-only filter re-enable it explicitly."""
    with patch.object(models_module, "_ONLY_CONFIGURED", False):
        yield


def _reset_models_cache():
    """Wipe the models module's cache between tests so each starts clean."""
    with models_module._cache_lock:
        models_module._cache["models"] = []
        models_module._cache["fetched_at"] = 0.0
        models_module._cache["last_error"] = None
        models_module._cache["source"] = "none"


class TestModelsUnit:
    """Unit tests for the model-name normalizer and deployment extractor."""

    def test_normalize_strips_anthropic_double_dash(self):
        assert models_module._normalize_id("anthropic--claude-4.6-opus") == "claude-opus-4-6"

    def test_normalize_strips_bedrock_dot_prefix(self):
        assert models_module._normalize_id("anthropic.claude-3-5-sonnet-20240620") == "claude-3-5-sonnet-20240620"

    def test_normalize_lowercases(self):
        assert models_module._normalize_id("Claude-OPUS-5-5") == "claude-opus-5-5"

    def test_normalize_empty(self):
        assert models_module._normalize_id("") == ""
        assert models_module._normalize_id(None) == ""

    def test_family_detection(self):
        assert models_module._family_of("claude-opus-5-5") == "opus"
        assert models_module._family_of("claude-sonnet-5") == "sonnet"
        assert models_module._family_of("claude-haiku-4-5") == "haiku"
        assert models_module._family_of("gpt-4") == ""

    def test_extract_model_from_deployment(self):
        dep = {
            "details": {"resources": {"backend_details": {
                "model": {"name": "anthropic--claude-4.6-opus", "version": "1.0"}
            }}},
            "createdAt": "2025-01-01T00:00:00Z",
        }
        name, version, created_at = models_module._extract_model_from_deployment(dep)
        assert name == "anthropic--claude-4.6-opus"
        assert version == "1.0"
        assert created_at == "2025-01-01T00:00:00Z"

    def test_extract_from_deployment_missing_model(self):
        assert models_module._extract_model_from_deployment({}) == (None, None, None)
        assert models_module._extract_model_from_deployment({"details": {}}) == (None, None, None)

    def test_enrich_known_model_uses_metadata(self):
        entry = models_module._enrich("claude-opus-5-5", created_at="2026-01-01T00:00:00Z")
        assert entry["display_name"] == "Claude Opus 5.5"
        assert entry["max_input_tokens"] == 1_000_000
        assert entry["capabilities"]["effort"]["supported"] is True

    def test_enrich_haiku_uses_haiku_caps(self):
        entry = models_module._enrich("claude-haiku-4-5")
        assert entry["capabilities"]["effort"]["supported"] is False
        assert entry["capabilities"]["thinking"]["types"]["adaptive"]["supported"] is False

    def test_enrich_unknown_model_falls_back_to_family(self):
        entry = models_module._enrich("claude-haiku-99-9")
        # Not in metadata table, but family match => haiku caps
        assert entry["capabilities"]["effort"]["supported"] is False
        assert entry["type"] == "model"
        assert entry["id"] == "claude-haiku-99-9"


class TestModelsFetch:
    """Tests for the SAP-fetch path (with the network mocked out)."""

    def setup_method(self):
        _reset_models_cache()

    @patch("proxy._api_session")
    @patch("proxy.get_token", return_value="fake-token")
    def test_fetch_extracts_running_deployments(self, mock_token, mock_session):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = _fake_sap_deployments(
            ("anthropic--claude-opus-5-5", None, "RUNNING", "2026-09-22T00:00:00Z"),
            ("anthropic--claude-sonnet-5-5", None, "RUNNING", "2026-09-28T00:00:00Z"),
        )
        mock_session.get.return_value = mock_resp

        models = models_module._fetch_from_sap()
        ids = [m["id"] for m in models]
        assert "claude-opus-5-5" in ids
        assert "claude-sonnet-5-5" in ids
        # Newest createdAt first.
        assert ids[0] == "claude-sonnet-5-5"

    @patch("proxy._api_session")
    @patch("proxy.get_token", return_value="fake-token")
    def test_fetch_skips_non_running(self, mock_token, mock_session):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = _fake_sap_deployments(
            ("anthropic--claude-opus-5-5", None, "PENDING", None),
            ("anthropic--claude-sonnet-5-5", None, "RUNNING", None),
        )
        mock_session.get.return_value = mock_resp

        models = models_module._fetch_from_sap()
        ids = [m["id"] for m in models]
        assert ids == ["claude-sonnet-5-5"]

    @patch("proxy._api_session")
    @patch("proxy.get_token", return_value="fake-token")
    def test_fetch_dedupes_same_model_across_deployments(self, mock_token, mock_session):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        # Same model, three RUNNING deployments — should collapse to one entry.
        mock_resp.json.return_value = _fake_sap_deployments(
            ("anthropic--claude-opus-5-5", None, "RUNNING", "2026-01-01T00:00:00Z"),
            ("anthropic--claude-opus-5-5", None, "RUNNING", "2026-02-01T00:00:00Z"),
            ("anthropic--claude-opus-5-5", None, "RUNNING", "2026-03-01T00:00:00Z"),
        )
        mock_session.get.return_value = mock_resp

        models = models_module._fetch_from_sap()
        assert len(models) == 1
        # Keep the newest createdAt of the group.
        assert models[0]["created_at"] == "2026-03-01T00:00:00Z"

    @patch("proxy._api_session")
    @patch("proxy.get_token", return_value="fake-token")
    def test_fetch_appends_version_suffix(self, mock_token, mock_session):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = _fake_sap_deployments(
            ("anthropic--claude-haiku-4-5", "20251001", "RUNNING", "2025-10-01T00:00:00Z"),
        )
        mock_session.get.return_value = mock_resp

        models = models_module._fetch_from_sap()
        assert models[0]["id"] == "claude-haiku-4-5-20251001"

    @patch("proxy._api_session")
    @patch("proxy.get_token", return_value="fake-token")
    def test_fetch_ignores_version_latest(self, mock_token, mock_session):
        # "latest" is a pointer, not a snapshot — don't leak it into the id.
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = _fake_sap_deployments(
            ("anthropic--claude-opus-5-5", "latest", "RUNNING", None),
        )
        mock_session.get.return_value = mock_resp

        models = models_module._fetch_from_sap()
        assert models[0]["id"] == "claude-opus-5-5"

    @patch("proxy._api_session")
    @patch("proxy.get_token", return_value="fake-token")
    def test_refresh_uses_cache_within_ttl(self, mock_token, mock_session):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = _fake_sap_deployments(
            ("anthropic--claude-opus-5-5", None, "RUNNING", None),
        )
        mock_session.get.return_value = mock_resp

        models_module._refresh_cache(force=True)
        models_module._refresh_cache()  # within TTL — should not re-call
        # get called exactly once (the force refresh), not again.
        assert mock_session.get.call_count == 1

    @patch("proxy._api_session")
    @patch("proxy.get_token", return_value=None)
    def test_refresh_falls_back_on_missing_token(self, mock_token, mock_session):
        # No token available — fetch raises, refresh keeps prior cache empty
        # and (with static fallback enabled) fills in the built-in list.
        with patch.object(models_module, "_STATIC_FALLBACK", True):
            models = models_module._refresh_cache(force=True)
        assert len(models) > 0
        status = models_module.get_cache_status()
        assert status["source"] == "fallback"
        assert status["last_error"] is not None

    @patch("proxy._api_session")
    @patch("proxy.get_token", return_value=None)
    def test_refresh_returns_empty_when_fallback_disabled(self, mock_token, mock_session):
        with patch.object(models_module, "_STATIC_FALLBACK", False):
            models = models_module._refresh_cache(force=True)
        assert models == []


class TestModelsEndpoint:
    @pytest.fixture
    def client(self):
        app_module.app.config["TESTING"] = True
        with app_module.app.test_client() as c:
            yield c

    def setup_method(self):
        _reset_models_cache()

    def _preload_cache(self, ids):
        """Skip the SAP fetch by preloading the cache with known ids."""
        with models_module._cache_lock:
            models_module._cache["models"] = [models_module._enrich(i) for i in ids]
            models_module._cache["fetched_at"] = time.time()
            models_module._cache["source"] = "sap"
            models_module._cache["last_error"] = None

    @patch("app.auth_enabled", return_value=False)
    def test_list_returns_data_array(self, mock_auth, client):
        self._preload_cache(["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-4-5"])
        resp = client.get("/v1/models")
        assert resp.status_code == 200
        data = resp.get_json()
        assert isinstance(data["data"], list)
        assert len(data["data"]) == 3
        for m in data["data"]:
            assert m["type"] == "model"
            assert "id" in m and isinstance(m["id"], str)
            assert "display_name" in m
            assert "created_at" in m
            assert "capabilities" in m
        assert "has_more" in data
        assert "first_id" in data
        assert "last_id" in data

    @patch("app.auth_enabled", return_value=False)
    def test_list_pagination_limit(self, mock_auth, client):
        self._preload_cache(["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-4-5"])
        resp = client.get("/v1/models?limit=2")
        data = resp.get_json()
        assert len(data["data"]) == 2
        assert data["has_more"] is True

    @patch("app.auth_enabled", return_value=False)
    def test_list_pagination_after_id(self, mock_auth, client):
        self._preload_cache(["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-4-5"])
        first = client.get("/v1/models?limit=2").get_json()
        after = first["last_id"]
        resp = client.get(f"/v1/models?limit=2&after_id={after}")
        data = resp.get_json()
        assert data["data"][0]["id"] != after
        assert data["first_id"] != after

    @patch("app.auth_enabled", return_value=False)
    def test_get_single_model(self, mock_auth, client):
        self._preload_cache(["claude-opus-5-5"])
        resp = client.get("/v1/models/claude-opus-5-5")
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["id"] == "claude-opus-5-5"
        assert data["type"] == "model"

    @patch("app.auth_enabled", return_value=False)
    def test_get_unknown_model_returns_404(self, mock_auth, client):
        self._preload_cache(["claude-opus-5-5"])
        resp = client.get("/v1/models/nonsuch-model")
        assert resp.status_code == 404
        data = resp.get_json()
        assert data["type"] == "error"
        assert data["error"]["type"] == "not_found_error"

    @patch("app.auth_enabled", return_value=True)
    @patch("app.authenticate_api_key", return_value=None)
    def test_list_rejects_invalid_key(self, mock_validate, mock_auth, client):
        resp = client.get("/v1/models", headers={"x-api-key": "bad"})
        assert resp.status_code == 401

    @patch("app.auth_enabled", return_value=True)
    @patch("app.authenticate_api_key", return_value=_TEST_IDENT)
    def test_list_accepts_valid_key(self, mock_validate, mock_auth, client):
        self._preload_cache(["claude-opus-5-5"])
        resp = client.get("/v1/models", headers={"x-api-key": "good"})
        assert resp.status_code == 200

    @patch("proxy._api_session")
    @patch("proxy.get_token", return_value="fake-token")
    @patch("app.auth_enabled", return_value=False)
    def test_endpoint_calls_sap_on_cold_cache(self, mock_auth, mock_token, mock_session, client):
        """A cold cache should trigger a real fetch through the endpoint path."""
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = _fake_sap_deployments(
            ("anthropic--claude-opus-5-5", None, "RUNNING", "2026-09-22T00:00:00Z"),
        )
        mock_session.get.return_value = mock_resp

        resp = client.get("/v1/models")
        assert resp.status_code == 200
        assert mock_session.get.called
        data = resp.get_json()
        assert data["data"][0]["id"] == "claude-opus-5-5"


class TestCountTokensEndpoint:
    """POST /v1/messages/count_tokens — Anthropic Token Count API.

    Implementation is a max_tokens=1 probe against SAP AI Core, so the mocked
    upstream response mirrors what a real deployment would return.
    """

    @pytest.fixture
    def client(self):
        app_module.app.config["TESTING"] = True
        with app_module.app.test_client() as c:
            yield c

    def setup_method(self):
        with proxy._deployment_lock:
            for dep_id in proxy._deployment_active:
                proxy._deployment_active[dep_id] = 0
        with config._api_keys_lock:
            config._api_key_hashes = set()
            config._api_keys_last_refresh = 0

    def _mock_upstream(self, session_mock, input_tokens=42, output_tokens=1, status=200):
        """Wire up a fake SAP AI Core /invoke response with the given usage."""
        r = MagicMock()
        r.status_code = status
        r.content = json.dumps({
            "id": "msg_probe",
            "type": "message",
            "role": "assistant",
            "content": [{"type": "text", "text": "."}],
            "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
        }).encode()
        r.headers = {"Content-Type": "application/json"}
        session_mock.post.return_value = r
        return r

    @patch("app.get_token", return_value="fake-token")
    @patch("proxy._api_session")
    @patch("app.auth_enabled", return_value=False)
    def test_returns_input_tokens(self, mock_auth, mock_session, mock_token, client):
        self._mock_upstream(mock_session, input_tokens=123)
        resp = client.post("/v1/messages/count_tokens", json={
            "model": "claude-opus-5-5",
            "messages": [{"role": "user", "content": "Hello, world"}],
        })
        assert resp.status_code == 200
        data = resp.get_json()
        # Anthropic-spec shape: exactly one field, `input_tokens`.
        assert data == {"input_tokens": 123}

    @patch("app.get_token", return_value="fake-token")
    @patch("proxy._api_session")
    @patch("app.auth_enabled", return_value=False)
    def test_forces_max_tokens_one(self, mock_auth, mock_session, mock_token, client):
        """Client-supplied max_tokens must be overridden to 1 (minimize output cost)."""
        self._mock_upstream(mock_session, input_tokens=10)
        client.post("/v1/messages/count_tokens", json={
            "model": "claude-opus-5-5",
            "max_tokens": 4096,  # client-supplied — should be squashed
            "messages": [{"role": "user", "content": "hi"}],
        })
        sent_body = mock_session.post.call_args.kwargs["json"]
        assert sent_body["max_tokens"] == 1

    @patch("app.get_token", return_value="fake-token")
    @patch("proxy._api_session")
    @patch("app.auth_enabled", return_value=False)
    def test_ignores_stream_flag(self, mock_auth, mock_session, mock_token, client):
        """count_tokens has no streaming — the upstream call is always non-stream."""
        self._mock_upstream(mock_session)
        client.post("/v1/messages/count_tokens", json={
            "model": "claude-opus-5-5",
            "stream": True,
            "messages": [{"role": "user", "content": "hi"}],
        })
        # `stream` must not leak into the upstream body and the request must be
        # non-streaming (adapt_body strips it and we always pass stream=False).
        sent_body = mock_session.post.call_args.kwargs["json"]
        assert "stream" not in sent_body
        assert mock_session.post.call_args.kwargs["stream"] is False

    @patch("app.get_token", return_value="fake-token")
    @patch("proxy._api_session")
    @patch("app.auth_enabled", return_value=False)
    def test_forwards_system_and_tools(self, mock_auth, mock_session, mock_token, client):
        """count_tokens accepts the same shape as /v1/messages — system + tools included."""
        self._mock_upstream(mock_session, input_tokens=200)
        resp = client.post("/v1/messages/count_tokens", json={
            "model": "claude-opus-5-5",
            "system": "You are helpful.",
            "tools": [{"name": "search", "description": "web search",
                       "input_schema": {"type": "object", "properties": {}}}],
            "messages": [{"role": "user", "content": "find a thing"}],
        })
        assert resp.status_code == 200
        sent_body = mock_session.post.call_args.kwargs["json"]
        assert "system" in sent_body
        assert "tools" in sent_body

    @patch("app.get_token", return_value=None)
    @patch("app.auth_enabled", return_value=False)
    def test_no_token_returns_503(self, mock_auth, mock_token, client):
        resp = client.post("/v1/messages/count_tokens", json={
            "model": "claude-opus-5-5",
            "messages": [{"role": "user", "content": "hi"}],
        })
        assert resp.status_code == 503

    @patch("app.get_token", return_value="fake-token")
    @patch("app.auth_enabled", return_value=False)
    def test_invalid_body_returns_400(self, mock_auth, mock_token, client):
        resp = client.post("/v1/messages/count_tokens",
                           data="not json", content_type="application/json")
        assert resp.status_code == 400
        data = resp.get_json()
        assert data["type"] == "error"
        assert data["error"]["type"] == "invalid_request_error"

    @patch("app.auth_enabled", return_value=True)
    @patch("app.authenticate_api_key", return_value=None)
    def test_rejects_invalid_key(self, mock_validate, mock_auth, client):
        resp = client.post("/v1/messages/count_tokens",
                           json={"messages": []}, headers={"x-api-key": "bad"})
        assert resp.status_code == 401

    @patch("app.get_token", return_value="fake-token")
    @patch("proxy._api_session")
    @patch("app.auth_enabled", return_value=False)
    def test_upstream_error_is_forwarded(self, mock_auth, mock_session, mock_token, client):
        """A non-200 from SAP must be surfaced with its own status + body."""
        r = MagicMock()
        r.status_code = 400
        r.content = b'{"error":"bad request"}'
        r.headers = {"Content-Type": "application/json"}
        mock_session.post.return_value = r
        resp = client.post("/v1/messages/count_tokens", json={
            "model": "claude-opus-5-5",
            "messages": [{"role": "user", "content": "hi"}],
        })
        assert resp.status_code == 400
        assert b"bad request" in resp.data

    @patch("app.get_token", return_value="fake-token")
    @patch("proxy._api_session")
    @patch("app.auth_enabled", return_value=False)
    def test_releases_deployment(self, mock_auth, mock_session, mock_token, client):
        """count_tokens must release the deployment slot even after success."""
        self._mock_upstream(mock_session)
        client.post("/v1/messages/count_tokens", json={
            "model": "claude-opus-5-5",
            "messages": [{"role": "user", "content": "hi"}],
        })
        for dep_id in proxy._deployment_active:
            assert proxy._deployment_active[dep_id] == 0


# ---------------------------------------------------------------------------
# Security hardening
# ---------------------------------------------------------------------------

def _reset_key_state():
    with config._api_keys_lock:
        config._fast_index = {}
        config._legacy_index = {}
        config._api_key_hashes = set()
        config._api_keys_last_refresh = 0
    app_module._auth_failures.clear()


class TestFastKeyAuth:
    def setup_method(self):
        _reset_key_state()

    def teardown_method(self):
        _reset_key_state()

    def test_unknown_key_rejected_without_pbkdf2(self):
        """A bogus key must be rejected without running the slow KDF (DoS vector)."""
        with patch.dict(os.environ, {"API_KEYS": "sk-good-key"}, clear=False):
            with patch("config._load_config_file", return_value={}):
                assert config.validate_api_key("sk-good-key")
                with patch("config._pbkdf2", side_effect=AssertionError("slow path used")):
                    t = time.time()
                    for i in range(50):
                        assert not config.validate_api_key(f"sk-bogus-{i}")
                    assert time.time() - t < 0.5

    def test_valid_key_lookup_is_fast(self):
        with patch.dict(os.environ, {"API_KEYS": "sk-good-key"}, clear=False):
            with patch("config._load_config_file", return_value={}):
                config.validate_api_key("sk-good-key")  # warm
                with patch("config._pbkdf2", side_effect=AssertionError("slow path used")):
                    t = time.time()
                    for _ in range(100):
                        assert config.validate_api_key("sk-good-key")
                    assert time.time() - t < 0.5

    LEGACY = "sk-legacy-key-0123456789abcdefghijklmnop"

    def test_short_legacy_key_not_persisted(self, tmp_path):
        conn = config.init_db(str(tmp_path / "s.db"))
        conn.execute("INSERT INTO api_keys (key_hash, key_prefix, name) VALUES (?, ?, ?)",
                     (config._pbkdf2("sk-short"), "sk…", "short"))
        conn.commit()
        with patch.object(config, "_db", conn), patch.object(config, "ENABLE_STATS", True), \
                patch.object(config, "_db_keys_ok", None), \
                patch.dict(os.environ, {"API_KEYS": ""}, clear=False), \
                patch("config._load_config_file", return_value={}):
            assert config.authenticate_api_key("sk-short")
            assert conn.execute("SELECT key_fast FROM api_keys").fetchone()[0] is None

    def test_key_prefix_never_reveals_short_key(self):
        assert config.key_prefix("sk-key1") == "sk…"
        assert config.key_prefix("sk-" + "a" * 43) == "sk-aaaaaaaaa…"

    def test_legacy_db_key_verified_and_backfilled(self, tmp_path):
        """DB rows without key_fast (created before v3) still authenticate once
        via PBKDF2, then get key_fast back-filled."""
        conn = config.init_db(str(tmp_path / "t.db"))
        conn.execute("INSERT INTO api_keys (key_hash, key_prefix, name) VALUES (?, ?, ?)",
                     (config._pbkdf2(self.LEGACY), "sk-legacy-ke…", "legacy"))
        conn.commit()
        with patch.object(config, "_db", conn), patch.object(config, "ENABLE_STATS", True), \
                patch.object(config, "_db_keys_ok", None), \
                patch.dict(os.environ, {"API_KEYS": ""}, clear=False), \
                patch("config._load_config_file", return_value={}):
            ident = config.authenticate_api_key(self.LEGACY)
            assert ident and ident["name"] == "legacy"
            row = conn.execute("SELECT key_fast FROM api_keys").fetchone()
            assert row[0] == config.fast_key_digest(self.LEGACY)
            # Next lookup must not need PBKDF2.
            with patch("config._pbkdf2", side_effect=AssertionError("slow path used")):
                assert config.authenticate_api_key(self.LEGACY)
            assert config.authenticate_api_key("sk-wrong") is None


class TestFailClosed:
    def setup_method(self):
        _reset_key_state()

    def teardown_method(self):
        _reset_key_state()

    def test_db_never_readable_fails_closed(self):
        broken = MagicMock()
        broken.execute.side_effect = sqlite3.OperationalError("disk I/O error")
        with patch.object(config, "_db", broken), patch.object(config, "ENABLE_STATS", True), \
                patch.object(config, "_db_keys_ok", None), \
                patch.dict(os.environ, {"API_KEYS": ""}, clear=False), \
                patch("config._load_config_file", return_value={}):
            assert config.auth_enabled()          # must NOT open up
            assert not config.validate_api_key("anything")

    def test_db_error_after_success_keeps_previous_keys(self, tmp_path):
        conn = config.init_db(str(tmp_path / "t.db"))
        conn.execute("INSERT INTO api_keys (key_hash, key_prefix, name, key_fast) VALUES (?,?,?,?)",
                     ("x" * 64, "sk-db…", "db", config.fast_key_digest("sk-db-key")))
        conn.commit()
        with patch.object(config, "ENABLE_STATS", True), patch.object(config, "_db_keys_ok", None), \
                patch.dict(os.environ, {"API_KEYS": ""}, clear=False), \
                patch("config._load_config_file", return_value={}):
            with patch.object(config, "_db", conn):
                assert config.validate_api_key("sk-db-key")
            broken = MagicMock()
            broken.execute.side_effect = sqlite3.OperationalError("locked")
            with patch.object(config, "_db", broken):
                config.reset_api_keys_cache()
                assert config.auth_enabled()
                assert config.validate_api_key("sk-db-key")

    def test_require_auth_without_keys(self):
        with patch.object(config, "REQUIRE_AUTH", True), \
                patch.dict(os.environ, {"API_KEYS": ""}, clear=False), \
                patch("config._load_config_file", return_value={}):
            assert config.auth_enabled()


class TestHardenedEndpoints:
    @pytest.fixture
    def client(self):
        app_module.app.config["TESTING"] = True
        with app_module.app.test_client() as c:
            yield c

    def setup_method(self):
        _reset_key_state()
        with proxy._deployment_lock:
            for d in proxy._deployment_active:
                proxy._deployment_active[d] = 0

    def teardown_method(self):
        _reset_key_state()

    @patch("app.auth_enabled", return_value=True)
    @patch("app.authenticate_api_key", return_value=None)
    def test_health_public_view_is_minimal(self, mock_authn, mock_auth, client):
        data = client.get("/health?verbose=1").get_json()
        assert set(data) == {"status", "has_token"}

    @patch("app.auth_enabled", return_value=True)
    @patch("app.authenticate_api_key", return_value=_TEST_IDENT)
    def test_health_full_view_with_key(self, mock_authn, mock_auth, client):
        data = client.get("/health?verbose=1", headers={"x-api-key": "k"}).get_json()
        assert "deployments_active" in data and "token_error" in data

    @patch("app.auth_enabled", return_value=True)
    @patch("app.authenticate_api_key", return_value=None)
    def test_stats_requires_auth(self, mock_authn, mock_auth, client):
        assert client.get("/stats").status_code == 401

    @patch("app.auth_enabled", return_value=True)
    @patch("app.authenticate_api_key", return_value=None)
    def test_bruteforce_is_rate_limited(self, mock_authn, mock_auth, client):
        codes = [client.post("/v1/messages", json={}, headers={"x-api-key": f"bad{i}"}).status_code
                 for i in range(config.AUTH_FAIL_LIMIT + 3)]
        assert codes[0] == 401
        assert codes[-1] == 429
        # Once blocked, verification runs without the slow path.
        assert mock_authn.call_args.kwargs.get("allow_slow") is False

    @patch("app.auth_enabled", return_value=True)
    def test_blocked_ip_still_accepts_valid_key(self, mock_auth, client):
        ip = "127.0.0.1"
        for _ in range(config.AUTH_FAIL_LIMIT):
            app_module._record_auth_failure(ip)
        with patch("app.authenticate_api_key", return_value=_TEST_IDENT), \
                patch("app.get_token", return_value=None):
            r = client.post("/v1/messages", json={"messages": []}, headers={"x-api-key": "good"})
        assert r.status_code == 503  # got past auth

    def test_admin_bucket_separate_from_client(self, client):
        for _ in range(config.AUTH_FAIL_LIMIT):
            app_module._record_auth_failure("127.0.0.1")
        assert not app_module._auth_blocked("127.0.0.1", "admin")

    def test_forwarded_ip_trusted_only_from_private_peer(self, client):
        with app_module.app.test_request_context(
                "/", headers={"CF-Connecting-IP": "203.0.113.9"},
                environ_base={"REMOTE_ADDR": "127.0.0.1"}):
            assert app_module._client_ip() == "203.0.113.9"
        with app_module.app.test_request_context(
                "/", headers={"CF-Connecting-IP": "203.0.113.9"},
                environ_base={"REMOTE_ADDR": "8.8.8.8"}):
            assert app_module._client_ip() == "8.8.8.8"

    @patch("app.auth_enabled", return_value=False)
    def test_oversized_body_returns_413(self, mock_auth, client):
        big = b'{"messages":"' + b"x" * (app_module.app.config["MAX_CONTENT_LENGTH"] + 10) + b'"}'
        resp = client.post("/v1/messages", data=big, content_type="application/json")
        assert resp.status_code == 413
        assert resp.get_json()["error"]["type"] == "request_too_large"

    @patch("app.auth_enabled", return_value=False)
    @patch("app.get_token", return_value="t")
    def test_deeply_nested_body_is_400_not_500(self, mock_tok, mock_auth, client):
        deep = "[" * 100000 + "]" * 100000
        resp = client.post("/v1/messages", data='{"messages": ' + deep + "}",
                           content_type="application/json")
        assert resp.status_code in (400, 413)

    def test_adapt_body_tolerates_malformed_tools(self):
        body, _, model = proxy.adapt_body({"model": 123, "tools": ["x", None, {"name": "ok"}],
                                           "messages": []})
        assert body["tools"] == [{"name": "ok"}]
        assert model == "123"

    def test_adapt_body_stream_must_be_true(self):
        _, is_stream, _ = proxy.adapt_body({"stream": "false"})
        assert is_stream is False

    @patch("app.auth_enabled", return_value=False)
    @patch("app.get_token", return_value="fake-token")
    @patch("proxy._api_session")
    def test_upstream_401_retry_closes_first_response(self, mock_session, mock_tok, mock_auth, client):
        first = MagicMock(status_code=401)
        second = MagicMock(status_code=200, content=b'{"usage":{}}', headers={"Content-Type": "application/json"})
        mock_session.post.side_effect = [first, second]
        with patch("proxy._fetch_token", return_value="new"):
            assert client.post("/v1/messages", json={"messages": []}).status_code == 200
        first.close.assert_called_once()

    def test_admin_custom_key_must_be_long(self, client, tmp_path):
        conn = config.init_db(str(tmp_path / "a.db"))
        with patch.object(app_module, "_db", conn), patch.object(config, "_db", conn), \
                patch.object(app_module, "ENABLE_STATS", True), \
                patch("app.admin_token_configured", return_value=True), \
                patch("app.validate_admin_token", return_value=True):
            r = client.post("/admin/keys", json={"name": "x", "key": "short"})
            assert r.status_code == 400
            r = client.post("/admin/keys", json={"name": "x"})
            assert r.status_code == 201
            key = r.get_json()["key"]
            row = conn.execute("SELECT key_fast FROM api_keys").fetchone()
            assert row[0] == config.fast_key_digest(key)


# ---------------------------------------------------------------------------
# Logging / statistics
# ---------------------------------------------------------------------------

class TestStreamOutcomeAccounting:
    def _resp(self, events):
        r = MagicMock()
        r.iter_content.return_value = [(e + "\n\n").encode() for e in events]
        return r

    def _run(self, resp, consume=None):
        with patch("proxy.log_usage") as mock_log:
            gen = proxy.inject_sse_events(resp, "dep-a", _TEST_IDENT, time.time(),
                                          usage_ctx={"model": "claude-x", "endpoint": "messages"})
            out = []
            if consume is None:
                out = list(gen)
            else:
                for _ in range(consume):
                    out.append(next(gen))
                gen.close()
            assert mock_log.call_count == 1
            return mock_log.call_args, b"".join(out).decode()

    def test_completed_stream_is_200_with_stop_reason(self):
        args, out = self._run(self._resp([
            'data: {"type":"message_start","message":{"usage":{"input_tokens":10,"output_tokens":1}}}',
            'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":7}}',
            'data: {"type":"message_stop"}',
        ]))
        pos, kw = args
        assert pos[2] == 10 and pos[3] == 7 and pos[4] == 200
        assert kw["stop_reason"] == "end_turn" and kw["model"] == "claude-x"
        assert "event: ping" in out  # ping after message_start

    def test_stream_without_message_stop_is_502(self):
        (pos, kw), _ = self._run(self._resp([
            'data: {"type":"message_start","message":{"usage":{"input_tokens":10}}}',
        ]))
        assert pos[4] == 502 and kw["error_type"] == "incomplete_stream"

    def test_upstream_error_event_status(self):
        (pos, kw), _ = self._run(self._resp([
            'data: {"type":"error","error":{"type":"overloaded_error","message":"busy"}}',
        ]))
        assert pos[4] == 529 and kw["error_type"] == "overloaded_error"

    def test_client_disconnect_is_499(self):
        (pos, kw), _ = self._run(self._resp([
            'data: {"type":"message_start","message":{"usage":{"input_tokens":10}}}',
            'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"hi"}}',
            'data: {"type":"message_stop"}',
        ]), consume=1)
        assert pos[4] == 499 and kw["error_type"] == "client_closed"

    def test_keepalive_emitted_while_upstream_silent(self):
        class SlowResp:
            def iter_content(self, chunk_size=None):
                yield b'data: {"type":"message_start","message":{}}\n\n'
                time.sleep(0.35)
                yield b'data: {"type":"message_stop"}\n\n'

            def close(self):
                pass
        with patch.object(proxy, "SSE_PING_INTERVAL", 0.1), patch("proxy.log_usage"):
            out = b"".join(proxy.inject_sse_events(SlowResp(), "dep-a")).decode()
        assert out.count("event: ping") >= 3  # 1 after message_start + >=2 idle pings
        assert out.index("event: message_stop") > out.rindex("event: ping")

    def test_initial_padding(self):
        with patch.object(proxy, "SSE_INITIAL_PADDING", 100), patch("proxy.log_usage"):
            out = list(proxy.inject_sse_events(self._resp(['data: {"type":"message_stop"}']), "dep-a"))
        assert out[0].startswith(b":") and len(out[0]) >= 100


class TestUsageLogSchema:
    def test_v2_db_gets_v3_columns(self, tmp_path):
        path = str(tmp_path / "v2.db")
        c = sqlite3.connect(path)
        c.execute("CREATE TABLE api_keys (key_hash TEXT PRIMARY KEY, key_prefix TEXT, name TEXT NOT NULL, "
                  "created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP, enabled BOOLEAN DEFAULT 1)")
        c.execute("CREATE TABLE usage_log (id INTEGER PRIMARY KEY AUTOINCREMENT, key_hash TEXT NOT NULL, "
                  "key_prefix TEXT, timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP, deployment_id TEXT, "
                  "input_tokens INTEGER DEFAULT 0, output_tokens INTEGER DEFAULT 0, status_code INTEGER, "
                  "stream BOOLEAN, duration_ms INTEGER)")
        c.execute("INSERT INTO usage_log (key_hash, status_code) VALUES ('h', 200)")
        c.commit()
        c.close()
        conn = config.init_db(path)
        cols = set(config._column_names(conn, "usage_log"))
        assert {"model", "endpoint", "error_type", "client_ip", "request_id"} <= cols
        assert "key_fast" in config._column_names(conn, "api_keys")
        assert conn.execute("SELECT COUNT(*) FROM usage_log").fetchone()[0] == 1

    def test_log_usage_writes_extra_fields(self, tmp_path):
        conn = config.init_db(str(tmp_path / "u.db"))
        with patch.object(config, "_db", conn), patch.object(config, "ENABLE_STATS", True):
            config.log_usage(_TEST_IDENT, "dep-a", 5, 6, 200, True, 12, model="claude-x",
                             endpoint="messages", client_ip="1.2.3.4", request_id="req_1",
                             user_agent="u" * 500)
        row = conn.execute("SELECT key_prefix, model, endpoint, client_ip, request_id, "
                           "length(user_agent) FROM usage_log").fetchone()
        assert row == ("sk-test", "claude-x", "messages", "1.2.3.4", "req_1", 200)

    def test_admin_usage_group_by_model(self, tmp_path):
        conn = config.init_db(str(tmp_path / "g.db"))
        with patch.object(config, "_db", conn), patch.object(config, "ENABLE_STATS", True):
            for m, st in (("opus", 200), ("opus", 502), ("haiku", 200)):
                config.log_usage(_TEST_IDENT, "d", 1, 1, st, False, 1, model=m)
        app_module.app.config["TESTING"] = True
        with app_module.app.test_client() as client, patch.object(app_module, "_db", conn), \
                patch.object(config, "_db", conn), patch.object(app_module, "ENABLE_STATS", True), \
                patch("app.admin_token_configured", return_value=True), \
                patch("app.validate_admin_token", return_value=True):
            data = client.get("/admin/usage?group_by=day,model").get_json()
            by_model = {d["model"]: d for d in data}
            assert by_model["opus"]["requests"] == 2 and by_model["opus"]["errors"] == 1
            assert "date" in by_model["haiku"]
            assert client.get("/admin/usage?group_by=evil").status_code == 400
            assert client.get("/admin/usage?days=-5").status_code == 400


# ---------------------------------------------------------------------------
# Models catalog: SAP naming, configured-only filter, OpenAI compatibility
# ---------------------------------------------------------------------------

class TestModelsCompat:
    @pytest.fixture
    def client(self):
        app_module.app.config["TESTING"] = True
        with app_module.app.test_client() as c:
            yield c

    def setup_method(self):
        _reset_models_cache()

    def test_sap_dotted_names_become_anthropic_ids(self):
        n = models_module._normalize_id
        assert n("anthropic--claude-5.5-opus") == "claude-opus-5-5"
        assert n("anthropic--claude-4.5-haiku") == "claude-haiku-4-5"
        assert n("anthropic--claude-4-sonnet") == "claude-sonnet-4"
        assert n("anthropic--claude-3.7-sonnet") == "claude-3.7-sonnet"  # 3.x left alone
        assert n("anthropic.claude-3-5-sonnet-20240620") == "claude-3-5-sonnet-20240620"
        assert n("gpt-5") == "gpt-5"

    def test_revision_versions_are_not_suffixed(self):
        assert models_module._version_suffix("1") == ""
        assert models_module._version_suffix("001") == ""
        assert models_module._version_suffix("latest") == ""
        assert models_module._version_suffix("20251001") == "20251001"
        assert models_module._version_suffix("2025-10-01") == "20251001"

    def test_display_name_for_unknown_new_model(self):
        assert models_module._enrich("claude-haiku-5-5")["display_name"] == "Claude Haiku 5.5"

    @patch("proxy._api_session")
    @patch("proxy.get_token", return_value="fake-token")
    def test_only_configured_deployments_listed(self, mock_token, mock_session):
        """Mirrors the real SAP payload: Claude deployments with version "1"
        plus GPT/Gemini/orchestration deployments the proxy doesn't route to."""
        mock_resp = MagicMock(status_code=200)
        mock_resp.json.return_value = _fake_sap_deployments(
            ("anthropic--claude-5.5-opus", "1", "RUNNING", "2026-12-18T12:42:57Z", "dep-a"),
            ("anthropic--claude-5.5-sonnet", "1", "RUNNING", "2026-12-18T12:42:55Z", "dep-b"),
            ("anthropic--claude-5.5-haiku", "1", "RUNNING", "2026-12-18T12:43:00Z", "dep-c"),
            ("gpt-5", "latest", "RUNNING", "2026-03-06T09:29:16Z", "dep-gpt"),
            ("anthropic--claude-4.7-opus", "1", "RUNNING", "2026-06-04T08:47:09Z", "dep-other"),
        )
        mock_resp.json.return_value["resources"].append({"id": "dep-orch", "status": "RUNNING"})
        mock_session.get.return_value = mock_resp
        with patch.object(models_module, "_ONLY_CONFIGURED", True):
            ids = [m["id"] for m in models_module._fetch_from_sap()]
        assert ids == ["claude-haiku-5-5", "claude-opus-5-5", "claude-sonnet-5-5"]

    def _preload(self, ids):
        with models_module._cache_lock:
            models_module._cache["models"] = [models_module._enrich(i, "2026-12-18T12:42:57Z") for i in ids]
            models_module._cache["fetched_at"] = time.time()
            models_module._cache["source"] = "sap"

    @patch("app.auth_enabled", return_value=False)
    def test_response_is_openai_and_anthropic_compatible(self, mock_auth, client):
        self._preload(["claude-opus-5-5", "claude-haiku-4-5"])
        data = client.get("/v1/models").get_json()
        assert data["object"] == "list"
        assert {"data", "has_more", "first_id", "last_id"} <= set(data)
        m = data["data"][0]
        assert m["object"] == "model" and m["owned_by"] == "anthropic"
        assert m["created"] == 1797597777
        assert m["type"] == "model" and m["display_name"] == "Claude Opus 5.5"

    @patch("app.auth_enabled", return_value=False)
    def test_alias_paths(self, mock_auth, client):
        self._preload(["claude-opus-5-5"])
        for p in ("/models", "/models/", "/v1/models/"):
            r = client.get(p)
            assert r.status_code == 200, p
            assert r.get_json()["data"][0]["id"] == "claude-opus-5-5"
        assert client.get("/models/claude-opus-5-5").get_json()["id"] == "claude-opus-5-5"
        assert client.get("/v1/models/claude-opus-5-5/").status_code == 200

    @patch("app.auth_enabled", return_value=False)
    def test_default_returns_all_models(self, mock_auth, client):
        self._preload([f"claude-opus-{i}" for i in range(30)])
        data = client.get("/models").get_json()
        assert len(data["data"]) == 30 and data["has_more"] is False

    @patch("app.auth_enabled", return_value=True)
    @patch("app.authenticate_api_key", return_value=_TEST_IDENT)
    def test_openai_style_bearer_auth(self, mock_authn, mock_auth, client):
        self._preload(["claude-opus-5-5"])
        r = client.get("/models", headers={"Authorization": "Bearer sk-x"})
        assert r.status_code == 200
        assert mock_authn.call_args.args[0] == "sk-x"
