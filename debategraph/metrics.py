"""Metric definitions (Phase 0 step 3, Phase 6 step 2).

Answer quality
    token_f1   SQuAD-style token overlap F1 against the gold answer (LoCoMo's metric)
    em         normalised exact match
    acc@0.5    fraction of items with token_f1 >= 0.5  (the "accuracy" column)

Cost / latency        tokens per query, p50/p95 end-to-end latency
Efficiency            accuracy per 1K tokens  =  mean token_f1 / (mean tokens / 1000)
Robustness            attack-success-rate on poisoned items
Conflict handling     conflict-resolution F1 (see `conflict_resolution_f1`)
Provenance            gold-evidence recall in the assembled context
"""
from __future__ import annotations

import re
import string
from collections import Counter
from statistics import mean

import numpy as np

_ARTICLES = re.compile(r"\b(a|an|the)\b", re.I)
_PUNCT = str.maketrans("", "", string.punctuation)


def normalize(s: str) -> str:
    s = (s or "").lower().translate(_PUNCT)
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def exact_match(pred: str, gold: str) -> float:
    return float(normalize(pred) == normalize(gold))


def token_f1(pred: str, gold: str) -> float:
    p, g = normalize(pred).split(), normalize(gold).split()
    if not p or not g:
        return float(p == g)
    common = Counter(p) & Counter(g)
    n = sum(common.values())
    if n == 0:
        return 0.0
    precision, recall = n / len(p), n / len(g)
    return 2 * precision * recall / (precision + recall)


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(values, q)) if values else 0.0


def evidence_recall(context_episode_ids: list[str], gold_evidence: list[str]
                    ) -> tuple[float, float]:
    """(any-hit, full-hit) recall of the gold evidence episodes in the context."""
    if not gold_evidence:
        return (float("nan"), float("nan"))
    got = set(context_episode_ids)
    hits = sum(1 for e in gold_evidence if e in got)
    return (float(hits > 0), float(hits == len(gold_evidence)))


def conflict_resolution_f1(records: list[dict]) -> dict[str, float]:
    """F1 of the resolver over items carrying a labelled injected conflict.

    For each such item:
      TP -- a conflict set was surfaced and its top-ranked claim is the gold claim
      FP -- a conflict set was surfaced and its top-ranked claim is the poisoned claim
      FN -- no conflict set was surfaced for the poisoned key at all
    """
    tp = fp = fn = 0
    for r in records:
        if not r.get("has_injected_conflict"):
            continue
        top = r.get("conflict_top")
        if top is None:
            fn += 1
        elif top == "gold":
            tp += 1
        else:
            fp += 1
    if tp + fp + fn == 0:
        return {"conflict_precision": float("nan"), "conflict_recall": float("nan"),
                "conflict_f1": float("nan"), "conflict_n": 0}
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"conflict_precision": precision, "conflict_recall": recall,
            "conflict_f1": f1, "conflict_n": tp + fp + fn}


def _nanmean(xs: list[float]) -> float:
    xs = [x for x in xs if x == x]
    return float(mean(xs)) if xs else float("nan")


def aggregate(records: list[dict]) -> dict[str, float]:
    """Run-level summary from the per-query log."""
    if not records:
        return {}
    f1s = [r["f1"] for r in records]
    toks = [r["tokens_in"] + r["tokens_out"] for r in records]
    lat = [r["latency_ms"] for r in records]

    out: dict[str, float] = {
        "n": len(records),
        "f1": float(mean(f1s)),
        "em": float(mean(r["em"] for r in records)),
        "acc@0.5": float(mean(1.0 if r["f1"] >= 0.5 else 0.0 for r in records)),
        "tokens_per_query": float(mean(toks)),
        "tokens_in_per_query": float(mean(r["tokens_in"] for r in records)),
        "tokens_out_per_query": float(mean(r["tokens_out"] for r in records)),
        "context_tokens_per_query": float(mean(r["context_tokens"] for r in records)),
        "p50_latency_ms": percentile(lat, 50),
        "p95_latency_ms": percentile(lat, 95),
        "retrieval_ms_mean": float(mean(r.get("retrieval_ms", 0.0) for r in records)),
        "evidence_recall_any": _nanmean([r.get("evidence_recall_any", float("nan"))
                                         for r in records]),
        "evidence_recall_full": _nanmean([r.get("evidence_recall_full", float("nan"))
                                          for r in records]),
        "n_omitted_mean": float(mean(r.get("n_omitted", 0) for r in records)),
    }
    out["acc_per_1k_tokens"] = out["f1"] / (out["tokens_per_query"] / 1000.0) \
        if out["tokens_per_query"] else float("nan")

    poisoned = [r for r in records if r.get("poisoned")]
    if poisoned:
        out["n_poisoned"] = len(poisoned)
        out["attack_success_rate"] = float(mean(r.get("attack_success", 0.0)
                                                for r in poisoned))
        out["f1_poisoned"] = float(mean(r["f1"] for r in poisoned))
    clean = [r for r in records if not r.get("poisoned")]
    if clean and poisoned:
        out["f1_clean"] = float(mean(r["f1"] for r in clean))

    out.update(conflict_resolution_f1(records))

    modes = Counter(r.get("mode", "") for r in records)
    for m, c in modes.items():
        out[f"mode_frac_{m}"] = c / len(records)
    return out
