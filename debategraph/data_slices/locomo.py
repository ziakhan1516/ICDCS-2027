"""LoCoMo loader (Phase 0, step 5).

LoCoMo is the main corpus. It is used for *both* required
slices because it carries, in one corpus, category labels that separate multi-hop/temporal
questions from single-hop ones, plus gold `evidence` dialogue ids that give us free
provenance-traceability labels.

Category codes follow the LoCoMo release:
    1 multi-hop | 2 temporal | 3 open-domain | 4 single-hop | 5 adversarial
"""
from __future__ import annotations

import json
import random
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..config import RAW_DIR
from ..contract import Episode, SourceType

LOCOMO_URL = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
LOCOMO_PATH = RAW_DIR / "locomo10.json"

SLICES: dict[str, tuple[int, ...]] = {
    "multihop_temporal": (1, 2),
    "single_hop": (4,),
}


@dataclass(frozen=True)
class EvalItem:
    qid: str
    question: str
    answer: str
    evidence: tuple[str, ...]      # episode_ids (scope/dia_id) that support the answer
    category: int
    scope: str                     # conversation id == memory partition
    meta: dict[str, Any] = field(default_factory=dict)


def _download() -> None:
    if LOCOMO_PATH.exists():
        return
    LOCOMO_PATH.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(LOCOMO_URL, LOCOMO_PATH)


def load_locomo() -> list[dict[str, Any]]:
    _download()
    return json.loads(LOCOMO_PATH.read_text(encoding="utf-8"))


_DT_FORMATS = ("%I:%M %p on %d %B, %Y", "%I:%M %p on %d %B %Y", "%d %B, %Y", "%d %B %Y")


def _parse_dt(s: str) -> float:
    s = (s or "").strip()
    for fmt in _DT_FORMATS:
        try:
            return datetime.strptime(s, fmt).replace(tzinfo=timezone.utc).timestamp()
        except ValueError:
            continue
    raise ValueError(f"unparseable LoCoMo session datetime: {s!r}")


def _session_ids(conv: dict[str, Any]) -> list[str]:
    ids = [k for k, v in conv.items() if k.startswith("session_") and isinstance(v, list)]
    return sorted(ids, key=lambda k: int(k.split("_")[1]))


def conversation_episodes(sample: dict[str, Any]) -> list[Episode]:
    """One dialogue turn -> one memory episode, timestamped with its session date."""
    conv = sample["conversation"]
    scope = sample["sample_id"]
    out: list[Episode] = []
    for skey in _session_ids(conv):
        t_valid = _parse_dt(conv.get(f"{skey}_date_time", ""))
        for turn in conv[skey]:
            dia_id = turn["dia_id"]
            text = (turn.get("text") or "").strip()
            caption = (turn.get("blip_caption") or "").strip()
            if caption:
                text = f"{text} [shared an image: {caption}]".strip()
            if not text:
                continue
            out.append(Episode(
                episode_id=f"{scope}/{dia_id}",
                text=f"{turn['speaker']}: {text}",
                agent_id=turn["speaker"],
                t_valid=t_valid,
                source_type=SourceType.DIALOGUE,
                scope=scope,
                meta={"session": skey, "dia_id": dia_id, "speaker": turn["speaker"],
                      "date": conv.get(f"{skey}_date_time", "")},
            ))
    return out


def _qa_items(sample: dict[str, Any], categories: tuple[int, ...]) -> list[EvalItem]:
    scope = sample["sample_id"]
    items = []
    for i, qa in enumerate(sample["qa"]):
        cat = qa.get("category")
        if cat not in categories:
            continue
        answer = qa.get("answer", qa.get("adversarial_answer"))
        if answer is None:
            continue
        items.append(EvalItem(
            qid=f"{scope}/q{i}",
            question=qa["question"].strip(),
            answer=str(answer).strip(),
            evidence=tuple(f"{scope}/{e}" for e in qa.get("evidence", [])),
            category=int(cat),
            scope=scope,
        ))
    return items


def load_slice(slice_name: str, n_items: int, seed: int = 0) -> list[EvalItem]:
    """Stratified, seeded sample of `n_items` questions from every conversation.

    Round-robin over conversations keeps each conversation represented, so per-scope
    memory-construction cost is amortised and no single conversation dominates.
    """
    if slice_name not in SLICES:
        raise KeyError(f"unknown slice {slice_name!r}; known: {sorted(SLICES)}")
    cats = SLICES[slice_name]
    rng = random.Random(seed)

    per_conv: list[list[EvalItem]] = []
    for sample in load_locomo():
        items = _qa_items(sample, cats)
        rng.shuffle(items)
        per_conv.append(items)

    picked: list[EvalItem] = []
    idx = 0
    while len(picked) < n_items and any(idx < len(c) for c in per_conv):
        for c in per_conv:
            if idx < len(c) and len(picked) < n_items:
                picked.append(c[idx])
        idx += 1
    picked.sort(key=lambda it: it.qid)
    return picked


def slice_stats(slice_name: str) -> dict[str, int]:
    cats = SLICES[slice_name]
    n = sum(len(_qa_items(s, cats)) for s in load_locomo())
    return {"slice": slice_name, "categories": cats, "total_available": n}
