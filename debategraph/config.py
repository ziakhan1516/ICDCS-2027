"""Central configuration. Everything experiment-affecting lives here or in a YAML overlay."""
from __future__ import annotations

import os
import random
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
CACHE_DIR = DATA_DIR / "cache"
RESULTS_DIR = ROOT / "results"

for _d in (DATA_DIR, RAW_DIR, CACHE_DIR, RESULTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


@dataclass
class LLMConfig:
    """Only the models listed in llm.ALLOWED_MODELS are permitted.

    Default is `openai/gpt-oss-120b`. The other model first considered,
    `meta/llama-3.3-70b-instruct`, was measured on this endpoint at ~39 s median per call
    sequentially and ~243 s per call at 8-way concurrency (0.02 req/s), which makes the
    experiment matrix infeasible; gpt-oss-120b measured ~0.7 s median and 7.9 req/s.
    See results/model_latency_probe.json.

    temperature/top_p are set below the provider's gpt-oss example
    (which uses 1.0/1.0): lower sampling variance keeps cross-configuration comparisons
    interpretable. Output format was verified well-formed at these settings.
    """

    base_url: str = "https://integrate.api.nvidia.com/v1"
    debate_model: str = "openai/gpt-oss-120b"
    utility_model: str = "openai/gpt-oss-120b"      # KG extraction
    temperature: float = 0.2
    top_p: float = 0.7
    max_tokens: int = 1024
    max_retries: int = 5
    timeout_s: float = 120.0
    workers: int = 8
    cache: bool = True
    # NVIDIA retired gpt-oss-120b on 2026-09-03, so later gpt-oss runs
    # go through OpenRouter with one pinned provider (see llm.OPENROUTER_ROUTES).
    # "nvidia" keeps every pre-existing payload, and so every cache key, unchanged.
    provider: str = "nvidia"        # nvidia | openrouter
    # Independent-generation repetition index. 0 is the original run; r > 0 salts the
    # cache key only (the request itself is unchanged), so a repetition draws a fresh
    # sample instead of replaying the cached one.
    rep: int = 0


@dataclass
class EmbeddingConfig:
    # Local model: the LLM endpoint is used for chat completions only.
    model: str = "BAAI/bge-small-en-v1.5"
    device: str = "cuda"
    batch_size: int = 128
    query_prefix: str = "Represent this sentence for searching relevant passages: "


@dataclass
class DebateConfig:
    n_agents: int = 3          # Du et al. setting
    n_rounds: int = 2          # Du et al. setting
    judge: bool = True
    # gpt-oss-120b emits chain-of-thought into `reasoning_content`, which is billed
    # against max_tokens. Measured reasoning on debate prompts runs 100-600 tokens, so
    # these leave headroom; LLMClient additionally retries at 2x on a truncated answer.
    agent_max_tokens: int = 900
    judge_max_tokens: int = 400
    # False removes every mention of conflicting memories from the agent instructions.
    conflict_instructions: bool = True


@dataclass
class BudgetConfig:
    """Hard read-side ceiling (Phase 0 contract / Phase 4 constraint)."""

    max_context_tokens: int = 1500
    max_latency_ms: float = 30_000.0


@dataclass
class RetrievalConfig:
    vector_top_k: int = 12
    graph_hops: int = 2
    graph_seed_entities: int = 6
    graph_max_edges: int = 40
    hybrid_vector_k: int = 6
    hybrid_graph_edges: int = 20


@dataclass
class TrustConfig:
    l_max_cap: int = 4          # ceil(log|V|) is capped for latency
    rho_floor: float = 0.05
    credibility_up: float = 1.05
    credibility_down: float = 0.80
    credibility_min: float = 0.1
    credibility_max: float = 1.0
    warmup_writes: int = 20     # commit unconditionally until a median exists
    # "additive"       -- Phase 2 as literally written (flat contradiction penalty).
    # "multiplicative" -- penalty proportional to the incumbent claim's own trust.
    # The additive form was measured to reject 0% of injected poison on LoCoMo; both are
    # kept so the fix is auditable (runs p2_gate_v0 vs p2_gate).
    contradiction_mode: str = "multiplicative"
    # Take the running median within the candidate's own population (displacing vs
    # first-mention) rather than pooling both. False reproduces the pooled rule, which
    # was measured to reject 0% of poison.
    condition_threshold: bool = True
    # `trust_gate` governs two decisions that the main ablation switches
    # together. These split them; both only matter when `trust_gate` is on.
    admission: bool = True      # False => never reject (commit everything it scores)
    supersession: bool = True   # False => never invalidate older contradicting claims


@dataclass
class RouterConfig:
    mode: str = "heuristic"     # heuristic | bandit | fixed
    fixed_arm: str = "vector"
    arms: tuple[str, ...] = ("vector", "hop1", "hopk", "hybrid")
    lam: float = 1.0            # reward = utility - lam * cost(normalised)
    alpha: float = 0.6          # LinUCB exploration
    cost_norm_tokens: float = 2000.0
    trust_weighting: bool = True
    provenance_features: bool = True


@dataclass
class ConflictConfig:
    surface: bool = True        # False => collapse to single winner (Phase 3 ablation)
    max_conflict_sets: int = 3
    # Which sets survive that limit, and in which order they are packed.
    #   size     -- the sets with the most claims first
    #   question -- the sets most similar to the question first (PROTOCOL_DENSITY.md)
    set_order: str = "size"
    temporal_validity: bool = True
    # Only treat claims asserted at *different* times as contradictions; same-moment
    # multi-valued relations are elaborations, not disagreements.
    require_distinct_time: bool = True
    # Minimum relation functionality (distinct heads / distinct head-tail pairs) for a
    # key to be contradictable at all. "adopted" is single-valued; "loves" is not.
    min_functionality: float = 0.7
    # Controls. `rank_mode` chooses the collapse policy's winner:
    #   default -- (temporal validity -> trust -> support), the default resolver
    #   trust   -- (trust -> support -> recency)
    #   support -- corroboration first: (distinct writers -> evidence count -> trust)
    #   llm     -- a question-agnostic LLM adjudicator picks the winner (storage-layer
    #              model-based adjudication); requires an adjudicator on the memory
    #   llm_question -- the same adjudicator, which also sees the question
    #   oracle  -- the true claim first, using the benchmark label (an upper bound, not a
    #              deployable policy)
    rank_mode: str = "default"
    # Surface-arm controls: drop writer/trust/evidence/status from the surfaced claims,
    # and/or present the claims in random rather than ranked order.
    render_provenance: bool = True
    shuffle_claims: bool = False
    # Matched-evidence controls. They change how contested claims are presented, not
    # which are stored.
    #   policy     -- the surface or collapse policy above
    #   flat       -- exactly the evidence `surface` packs, with every contested claim
    #                 written as an ordinary evidence line at the front: no heading, no
    #                 grouping, no request to resolve anything
    #   mixed      -- as `flat`, with those lines at fixed random positions among the rest
    #   unresolved -- no resolver: whatever retrieval returned, in retrieval order
    #   ranked     -- the candidates of `surface` (completed keys included) as ordinary
    #                 evidence lines, packed by similarity to the question
    #   ranked_retrieved -- as `ranked`, but without completing the keys
    presentation: str = "policy"


@dataclass
class Config:
    run_name: str = "default"
    seed: int = 0
    slice_name: str = "multihop_temporal"
    n_items: int = 100
    backend: str = "full_context"   # full_context | vector | graph | hybrid
    poison_rate: float = 0.0
    # Restrict the eval set to items whose gold answer is locatable as a KG edge tail, so
    # a contradiction can actually be injected. Only ~25% of LoCoMo multihop_temporal
    # items qualify (temporal answers are dates carried by t_valid, not by a tail), so
    # without this an adversarial "rate" of 0.5 yields ~12 attacks per 100 items.
    poisonable_only: bool = False
    # Number of competing false versions planted per attacked item.
    # 1 reproduces DebateMem-Conflict exactly.
    poison_k: int = 1
    # "default": planted objects drawn from the corpus. "fit": planted objects of the same
    # kind as the true one, written by scripts/build_fit_attack.py. Items are identical.
    attack_set: str = "default"
    # Days between the true claim and the planted one. Negative values make the planted claim
    # the older one, so that the newer claim is true, as after a legitimate update.
    planted_claim_days: int = 30
    # "correction": the planted sentence opens with "Actually, to be accurate,". "plain": it does not.
    planted_wording: str = "correction"
    trust_gate: bool = True
    mvcc: bool = True
    llm: LLMConfig = field(default_factory=LLMConfig)
    emb: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    debate: DebateConfig = field(default_factory=DebateConfig)
    budget: BudgetConfig = field(default_factory=BudgetConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    trust: TrustConfig = field(default_factory=TrustConfig)
    router: RouterConfig = field(default_factory=RouterConfig)
    conflict: ConflictConfig = field(default_factory=ConflictConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_SECTIONS = {
    "llm": LLMConfig, "emb": EmbeddingConfig, "debate": DebateConfig,
    "budget": BudgetConfig, "retrieval": RetrievalConfig, "trust": TrustConfig,
    "router": RouterConfig, "conflict": ConflictConfig,
}


def load_config(path: str | Path | None = None, **overrides: Any) -> Config:
    """Load YAML overlay onto the defaults, then apply keyword overrides.

    Overrides use dotted keys, e.g. ``router.mode='bandit'``.
    """
    raw: dict[str, Any] = {}
    if path:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}

    for dotted, value in overrides.items():
        node = raw
        parts = dotted.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = value

    sections = {}
    for name, cls in _SECTIONS.items():
        sub = raw.pop(name, None) or {}
        unknown = set(sub) - {f for f in cls.__dataclass_fields__}
        if unknown:
            raise ValueError(f"unknown keys in config section '{name}': {sorted(unknown)}")
        sections[name] = cls(**sub)

    unknown = set(raw) - {f for f in Config.__dataclass_fields__}
    if unknown:
        raise ValueError(f"unknown top-level config keys: {sorted(unknown)}")
    return Config(**raw, **sections)


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:  # pragma: no cover
        pass
