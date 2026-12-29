"""LLM client for OpenAI-compatible endpoints (NVIDIA and OpenRouter).

Only the models in ALLOWED_MODELS are reachable. Every call is cached on disk keyed
by the full request payload, so re-running an experiment is free and deterministic-by-
replay. Token usage is always reported from the *stored* usage record, so cost metrics
do not depend on whether a call was served from cache.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from .config import CACHE_DIR, LLMConfig

# Model roster. The payloads of the first two must stay byte-identical so that an existing
# response cache still replays, which is why MODEL_EXTRA has no entry
# for them and `extra_body` is omitted from the payload entirely when unset.
ALLOWED_MODELS = (
    "meta/llama-3.3-70b-instruct",
    "openai/gpt-oss-120b",
    "deepseek-ai/deepseek-v4-pro-0813",
    "deepseek-ai/deepseek-v4-flash-0731",
    "moonshotai/kimi-k3",
    "nvidia/nemotron-3-ultra-550b-a55b",
    "meta-llama/llama-3.3-70b-instruct",        # OpenRouter id
)

# Endpoints. "nvidia" served the initial runs; "openrouter" was added after NVIDIA
# retired gpt-oss-120b (410 Gone, end of life 2026-09-03).
PROVIDERS: dict[str, tuple[str | None, str]] = {
    "nvidia": (None, "NVIDIA_API_KEY"),     # None => keep LLMConfig.base_url
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
}

# OpenRouter serves each open model through many hosts with different quantisation. Each
# model is pinned to ONE full-precision host with fallbacks off, so every call in a run hits
# the same weights, and `require_parameters` refuses any host that would drop temperature/
# top_p. gpt-oss reasoning effort is set to "medium", the model's default and therefore
# what the NVIDIA runs (which never set it) used. These extras are part of the payload, so
# OpenRouter calls can never collide with NVIDIA cache entries for the same model id.
OPENROUTER_ROUTES: dict[str, dict] = {
    # Crusoe rather than DeepInfra: both serve bf16 weights, but DeepInfra measured ~12 s
    # per debate round against Crusoe's ~1.3 s (2026-11-21), which decided feasibility.
    "openai/gpt-oss-120b": {
        "provider": {"only": ["crusoe/bf16"], "allow_fallbacks": False,
                     "require_parameters": True},
        "reasoning": {"effort": "medium"},
    },
    "meta-llama/llama-3.3-70b-instruct": {
        "provider": {"only": ["coreweave/fp16"], "allow_fallbacks": False,
                     "require_parameters": True},
    },
}

# Per-model request extras. Each new model exposes its own reasoning switch under a
# different key, and an unrecognised shape is ignored rather than rejected, so the shapes
# are recorded per model rather than guessed at call sites. Hidden thinking is disabled
# wherever the option exists: the debate protocol already asks for "REASONING:" in the
# visible answer, and a second hidden channel would inflate measured token cost and make
# the comparison against the gpt-oss runs unequal.
# Sampling parameters some models refuse to let us set. kimi-k3 rejects any top_p other
# than 0.95 with a 400 rather than clamping it, so the value is pinned per model and the
# deviation from the default T=0.2/p=0.7 is recorded rather than hidden.
MODEL_PARAMS: dict[str, dict] = {
    "moonshotai/kimi-k3": {"top_p": 0.95},
}

MODEL_EXTRA: dict[str, dict] = {
    "deepseek-ai/deepseek-v4-pro-0813": {"chat_template_kwargs": {"thinking": False}},
    "deepseek-ai/deepseek-v4-flash-0731": {"chat_template_kwargs": {"thinking": False}},
    "nvidia/nemotron-3-ultra-550b-a55b": {"chat_template_kwargs": {"enable_thinking": False}},
    "moonshotai/kimi-k3": {"reasoning_effort": "low"},
}

# Ceiling for the truncated-reasoning escalation (the provider's gpt-oss example uses 4096).
MAX_OUTPUT_TOKENS = 4096

Message = dict[str, str]


class LLMError(RuntimeError):
    pass


@dataclass(frozen=True)
class LLMResponse:
    text: str
    tokens_in: int
    tokens_out: int
    latency_ms: float
    cached: bool
    model: str


class _Cache:
    """Thread-safe SQLite key/value cache."""

    def __init__(self, path: Path):
        self._lock = threading.Lock()
        # timeout: several run_grid processes may share this file (runs in
        # parallel); WAL serialises writers, and a generous busy-wait avoids "locked".
        self._con = sqlite3.connect(path, check_same_thread=False, timeout=120)
        self._con.execute("PRAGMA journal_mode=WAL")
        self._con.execute("CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT)")
        self._con.commit()

    def get(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._con.execute("SELECT v FROM kv WHERE k=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key: str, value: dict[str, Any]) -> None:
        with self._lock:
            self._con.execute("INSERT OR REPLACE INTO kv VALUES (?,?)",
                              (key, json.dumps(value, ensure_ascii=False)))
            self._con.commit()


class LLMClient:
    def __init__(self, cfg: LLMConfig, api_key: str | None = None,
                 cache_path: Path | None = None):
        self.cfg = cfg
        self._cache = _Cache(cache_path or CACHE_DIR / "llm_cache.sqlite") if cfg.cache else None
        if cfg.provider not in PROVIDERS:
            raise LLMError(f"unknown provider {cfg.provider!r}; expected {sorted(PROVIDERS)}")
        base, key_env = PROVIDERS[cfg.provider]
        self._base_url = base or cfg.base_url
        self._key_env = key_env
        self._key = api_key or os.environ.get(key_env, "")
        self._client = None
        self._client_lock = threading.Lock()
        self.calls = 0
        self.cache_hits = 0
        self.empty_content = 0

    # -- internals ---------------------------------------------------------
    def _ensure_client(self):
        if self._client is None:
            with self._client_lock:
                if self._client is None:
                    if not self._key:
                        raise LLMError(
                            f"{self._key_env} is not set. Export it (or put it in .env) "
                            "before running anything that needs a live LLM call.")
                    from openai import OpenAI

                    self._client = OpenAI(base_url=self._base_url, api_key=self._key,
                                          timeout=self.cfg.timeout_s)
        return self._client

    @staticmethod
    def _key_for(payload: dict[str, Any]) -> str:
        blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _call(self, client, payload: dict[str, Any]) -> dict[str, Any]:
        """One completion, with the gpt-oss truncated-reasoning guard.

        gpt-oss-120b streams chain-of-thought into `reasoning_content`, which is billed
        against max_tokens. When the reasoning consumes the whole budget, `content` comes
        back empty and the answer is lost. Rather than silently fall back to the raw
        chain-of-thought, retry once with double the budget; only if that also fails do
        we fall back, and the event is counted.
        """
        tokens_in = tokens_out = 0
        base = payload["max_tokens"]
        for budget in (base, min(base * 2, MAX_OUTPUT_TOKENS),
                       min(base * 4, MAX_OUTPUT_TOKENS)):
            completion = client.chat.completions.create(
                stream=False, **{**payload, "max_tokens": budget})
            msg = completion.choices[0].message
            usage = completion.usage
            tokens_in = int(getattr(usage, "prompt_tokens", 0) or 0)
            tokens_out += int(getattr(usage, "completion_tokens", 0) or 0)
            text = (msg.content or "").strip()
            if text:
                return {"text": text, "tokens_in": tokens_in, "tokens_out": tokens_out}
            if completion.choices[0].finish_reason != "length" \
                    or budget >= MAX_OUTPUT_TOKENS:
                break
        self.empty_content += 1
        # NVIDIA exposes the hidden channel as `reasoning_content`, OpenRouter as `reasoning`.
        text = (getattr(msg, "reasoning_content", None)
                or getattr(msg, "reasoning", None) or "").strip()
        # Flagged so the cache never replays an unusable answer.
        return {"text": text, "tokens_in": tokens_in, "tokens_out": tokens_out,
                "empty": True}

    # -- public ------------------------------------------------------------
    def chat(self, messages: Sequence[Message], *, model: str | None = None,
             temperature: float | None = None, max_tokens: int | None = None,
             top_p: float | None = None) -> LLMResponse:
        model = model or self.cfg.debate_model
        if model not in ALLOWED_MODELS:
            raise LLMError(f"model {model!r} is not in the roster {ALLOWED_MODELS}")
        payload = {
            "model": model,
            "messages": list(messages),
            "temperature": self.cfg.temperature if temperature is None else temperature,
            "top_p": self.cfg.top_p if top_p is None else top_p,
            "max_tokens": self.cfg.max_tokens if max_tokens is None else max_tokens,
        }
        # Both are applied only when the model needs them, so other payloads -- and therefore
        # their cache keys -- are unchanged and the inherited cache keeps replaying.
        payload.update(MODEL_PARAMS.get(model, {}))
        if self.cfg.provider == "openrouter":
            # NVIDIA-specific switches (chat_template_kwargs) do not apply here, and an
            # unpinned model would be load-balanced across hosts with different weights.
            if model not in OPENROUTER_ROUTES:
                raise LLMError(f"no pinned OpenRouter route for {model!r}")
            payload["extra_body"] = OPENROUTER_ROUTES[model]
        else:
            extra = MODEL_EXTRA.get(model)
            if extra:
                payload["extra_body"] = extra
        # Salts that change the cache key without changing the request. Absent for the
        # NVIDIA provider at rep 0, so every pre-existing key is reproduced exactly.
        salt = {}
        if self.cfg.provider != "nvidia":
            salt["_provider"] = self.cfg.provider
        if self.cfg.rep:
            salt["_rep"] = int(self.cfg.rep)
        key = self._key_for({**payload, **salt} if salt else payload)

        if self._cache is not None:
            hit = self._cache.get(key)
            if hit is not None and hit.get("empty"):
                hit = None          # never replay a call that lost its answer
            if hit is not None:
                self.cache_hits += 1
                return LLMResponse(hit["text"], hit["tokens_in"], hit["tokens_out"],
                                   hit["latency_ms"], True, model)

        client = self._ensure_client()
        last_err: Exception | None = None
        for attempt in range(self.cfg.max_retries):
            t0 = time.perf_counter()
            try:
                rec = self._call(client, payload)
            except Exception as exc:  # network / rate limit / transient server errors
                last_err = exc
                time.sleep(min(2.0 * (2 ** attempt), 30.0))
                continue
            latency_ms = (time.perf_counter() - t0) * 1000.0
            rec["latency_ms"] = latency_ms
            self.calls += 1
            if self._cache is not None:
                # Outside the retry: a cache-write failure must never re-buy the call.
                try:
                    self._cache.put(key, rec)
                except sqlite3.Error as exc:
                    print(f"  warning: cache write failed ({exc}); result kept, not cached")
            return LLMResponse(rec["text"], rec["tokens_in"], rec["tokens_out"],
                               latency_ms, False, model)
        raise LLMError(f"chat failed after {self.cfg.max_retries} attempts: {last_err}")


class StubLLM:
    """Deterministic offline stand-in used by tests and by `--dry-run`.

    It never contacts the network. Answers are drawn from the retrieved context so the
    plumbing (context assembly -> debate -> scoring) can be exercised without an API key.
    """

    def __init__(self, cfg: LLMConfig | None = None):
        self.cfg = cfg or LLMConfig()
        self.calls = 0
        self.cache_hits = 0
        self.empty_content = 0

    def chat(self, messages, *, model=None, temperature=None, max_tokens=None,
             top_p=None) -> LLMResponse:
        self.calls += 1
        text = "\n".join(m["content"] for m in messages)
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]
        return LLMResponse(
            text=f"REASONING: stub response.\nANSWER: stub-{digest}",
            tokens_in=max(1, len(text) // 4),
            tokens_out=12,
            latency_ms=1.0,
            cached=False,
            model=model or self.cfg.debate_model,
        )


def load_dotenv(path: Path | None = None) -> None:
    """Minimal .env loader (avoids an extra dependency)."""
    from .config import ROOT

    path = path or ROOT / ".env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
