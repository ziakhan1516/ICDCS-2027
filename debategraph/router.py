"""Phase 4 -- the retrieval router.

Per query, choose a retrieval mode m in {vector, hop1, hopk, hybrid} from features x(q)
under a hard token budget. Two policies share one interface:

  * `heuristic` -- a fixed, inspectable cold-start rule (also the permanent ablation
    baseline);
  * `bandit`    -- disjoint LinUCB with reward = utility - lambda * normalised cost.

`fixed` pins a single arm and gives the always-vector / always-graph ablations.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import RouterConfig

FEATURE_NAMES = (
    "structural_complexity",
    "temporal_marker",
    "comparative_marker",
    "predicted_hops",
    "seed_density",
    "n_seeds",
    "budget_frac",
    "conflict_flag",
    "bias",
)

_TEMPORAL = re.compile(
    r"\b(when|what date|how long|before|after|earlier|later|first|last|recently|"
    r"since|until|ago|year|month|week|day)\b", re.I)
_COMPARATIVE = re.compile(
    r"\b(more|most|less|least|than|compare|both|same|different|between|which of)\b", re.I)
_MULTIHOP = re.compile(
    r"\b(who also|what else|and then|because|reason|caused|led to|after that|"
    r"as a result)\b", re.I)


def featurize(question: str, *, n_seeds: int, seed_density: float,
              budget_tokens: int, max_budget_tokens: int,
              conflict_flag: bool, use_provenance: bool = True) -> dict[str, float]:
    """x(q) -- all features are cheap and computed before any retrieval."""
    n_words = len(question.split())
    n_clauses = 1 + question.count(",") + len(re.findall(r"\b(and|who|which|that)\b",
                                                         question, re.I))
    temporal = 1.0 if _TEMPORAL.search(question) else 0.0
    comparative = 1.0 if _COMPARATIVE.search(question) else 0.0
    multihop_cue = 1.0 if _MULTIHOP.search(question) else 0.0
    predicted_hops = 1.0 + min(1.0, 0.5 * multihop_cue + 0.3 * comparative +
                               0.2 * max(0.0, (n_clauses - 2) / 2.0))
    feats = {
        "structural_complexity": min(1.0, n_words / 30.0),
        "temporal_marker": temporal,
        "comparative_marker": comparative,
        "predicted_hops": (predicted_hops - 1.0),          # in [0, 1]
        "seed_density": min(1.0, seed_density / 20.0),
        "n_seeds": min(1.0, n_seeds / 6.0),
        "budget_frac": min(1.0, budget_tokens / max(1, max_budget_tokens)),
        "conflict_flag": 1.0 if conflict_flag else 0.0,
        "bias": 1.0,
    }
    if not use_provenance:   # ablation: hide provenance/conflict signal from the router
        feats["conflict_flag"] = 0.0
        feats["seed_density"] = 0.0
    return feats


def to_vector(feats: dict[str, float]) -> np.ndarray:
    return np.array([feats[k] for k in FEATURE_NAMES], dtype=np.float64)


def heuristic_arm(feats: dict[str, float], budget_tokens: int) -> str:
    """Cold-start rule (Phase 4, step 1)."""
    if feats["n_seeds"] <= 0.0:
        return "vector"
    if budget_tokens < 600:
        return "vector"
    if feats["conflict_flag"] > 0.0:
        return "hybrid"
    if feats["predicted_hops"] >= 0.5:
        return "hopk"
    if feats["temporal_marker"] > 0.0 or feats["comparative_marker"] > 0.0:
        return "hop1"
    return "vector"


@dataclass
class LinUCB:
    arms: tuple[str, ...]
    d: int
    alpha: float = 0.6
    A: dict[str, np.ndarray] = field(default_factory=dict)
    b: dict[str, np.ndarray] = field(default_factory=dict)
    pulls: dict[str, int] = field(default_factory=dict)

    def __post_init__(self):
        for a in self.arms:
            self.A.setdefault(a, np.eye(self.d))
            self.b.setdefault(a, np.zeros(self.d))
            self.pulls.setdefault(a, 0)

    def select(self, x: np.ndarray) -> str:
        best, best_p = self.arms[0], -np.inf
        for a in self.arms:
            A_inv = np.linalg.inv(self.A[a])
            theta = A_inv @ self.b[a]
            p = float(theta @ x + self.alpha * np.sqrt(x @ A_inv @ x))
            if p > best_p:
                best, best_p = a, p
        return best

    def update(self, arm: str, x: np.ndarray, reward: float) -> None:
        self.A[arm] += np.outer(x, x)
        self.b[arm] += reward * x
        self.pulls[arm] += 1

    def to_json(self) -> dict:
        return {"arms": list(self.arms), "d": self.d, "alpha": self.alpha,
                "A": {a: self.A[a].tolist() for a in self.arms},
                "b": {a: self.b[a].tolist() for a in self.arms},
                "pulls": dict(self.pulls)}

    @classmethod
    def from_json(cls, obj: dict) -> "LinUCB":
        m = cls(tuple(obj["arms"]), obj["d"], obj["alpha"])
        m.A = {a: np.array(v) for a, v in obj["A"].items()}
        m.b = {a: np.array(v) for a, v in obj["b"].items()}
        m.pulls = dict(obj["pulls"])
        return m


class Router:
    def __init__(self, cfg: RouterConfig, state_path: str | Path | None = None):
        self.cfg = cfg
        self.bandit = LinUCB(cfg.arms, len(FEATURE_NAMES), cfg.alpha)
        self.state_path = Path(state_path) if state_path else None
        if self.state_path and self.state_path.exists():
            self.bandit = LinUCB.from_json(json.loads(self.state_path.read_text()))
        self.decisions: list[str] = []

    def select(self, feats: dict[str, float], budget_tokens: int) -> str:
        if self.cfg.mode == "fixed":
            arm = self.cfg.fixed_arm
        elif self.cfg.mode == "bandit":
            arm = self.bandit.select(to_vector(feats))
        else:
            arm = heuristic_arm(feats, budget_tokens)
        self.decisions.append(arm)
        return arm

    def reward(self, utility: float, tokens: int) -> float:
        return float(utility - self.cfg.lam * (tokens / self.cfg.cost_norm_tokens))

    def update(self, feats: dict[str, float], arm: str, utility: float,
               tokens: int) -> float:
        r = self.reward(utility, tokens)
        # Backends that do not route (full_context) report a mode outside the arm set and
        # a feature dict that is not x(q); there is nothing to learn from those.
        if self.cfg.mode == "bandit" and arm in self.cfg.arms \
                and set(FEATURE_NAMES) <= set(feats):
            self.bandit.update(arm, to_vector(feats), r)
        return r

    def save(self) -> None:
        if self.state_path:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            self.state_path.write_text(json.dumps(self.bandit.to_json()), encoding="utf-8")

    def arm_counts(self) -> dict[str, int]:
        return {a: self.decisions.count(a) for a in self.cfg.arms}
