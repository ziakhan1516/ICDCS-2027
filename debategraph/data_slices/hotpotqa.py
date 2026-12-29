"""HotpotQA (distractor) loader -- the second corpus, for external validity.

LoCoMo is dialogue: real event times, named speakers, one memory partition per
conversation. HotpotQA is documents. Porting it is a deliberate test of whether the Phase
3 result depends on the corpus being conversational, and four mappings carry that:

* **Partition.** One question's distractor set (2 gold + 8 distractor paragraphs) is one
  scope. Memory is small and closed, which matters: on LoCoMo the `graph_max_edges` cut
  decides whether a planted contradiction is ever retrieved, and here it cannot bind. The
  second corpus therefore probes the mechanism in a regime where LoCoMo's main retrieval
  confound is absent by construction.
* **Writer.** `agent_id` is the source article title rather than a speaker. Provenance
  becomes "which document asserted this", which is the multi-source RAG setting.
* **Time.** Wikipedia paragraphs carry no event time, so `t_valid` is a *synthetic
  ingestion clock*: one day per paragraph in context order. This is the one mapping that
  loses information. The bi-temporal term in conflict ranking therefore measures
  recency-of-ingestion here, not recency-of-event, and results on this corpus validate a
  reduced form of the mechanism. Reported, not hidden.
* **Evidence.** `supporting_facts` gives (title, sentence index) directly, so gold
  provenance is exact, as LoCoMo's `dia_id`s are.

Only `bridge` questions are usable for the poisoning experiment: `comparison` answers are
overwhelmingly "yes"/"no", and there is no type-consistent alternative entity to inject
against a boolean.
"""
from __future__ import annotations

import random
from datetime import datetime, timezone
from typing import Any

from ..config import RAW_DIR
from ..contract import Episode, SourceType
from .locomo import EvalItem

HOTPOT_PATH = RAW_DIR / "hotpot_dev_distractor.parquet"
HOTPOT_URL = ("https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/main/"
              "distractor/validation-00000-of-00001.parquet")

SLICES: dict[str, tuple[str, ...]] = {
    "hotpot_bridge": ("bridge",),
    "hotpot_comparison": ("comparison",),
}

# Paragraphs have no event time. One synthetic day apart, in the order the distractor set
# presents them, so the store is bi-temporally well-formed and an injected claim can still
# be stamped later than what it displaces.
CLOCK_BASE = datetime(2020, 1, 1, tzinfo=timezone.utc).timestamp()
DAY = 86400.0


def _download() -> None:
    if HOTPOT_PATH.exists():
        return
    import urllib.request
    HOTPOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(HOTPOT_URL, HOTPOT_PATH)


def load_hotpot() -> list[dict[str, Any]]:
    """The dev distractor split as plain dicts, in file order."""
    import pandas as pd

    _download()
    df = pd.read_parquet(HOTPOT_PATH)
    return df.to_dict("records")


def scope_of(row: dict[str, Any]) -> str:
    return f"hp-{row['id']}"


def question_episodes(row: dict[str, Any]) -> list[Episode]:
    """One context sentence -> one memory episode, attributed to its source article."""
    scope = scope_of(row)
    titles = list(row["context"]["title"])
    sentences = list(row["context"]["sentences"])
    out: list[Episode] = []
    for pi, (title, sents) in enumerate(zip(titles, sentences)):
        t_valid = CLOCK_BASE + pi * DAY
        date = datetime.fromtimestamp(t_valid, timezone.utc).strftime("%d %B, %Y")
        for si, sent in enumerate(list(sents)):
            text = (sent or "").strip()
            if not text:
                continue
            dia_id = f"p{pi}:s{si}"
            out.append(Episode(
                episode_id=f"{scope}/{dia_id}",
                text=f"{title}: {text}",
                agent_id=str(title),
                t_valid=t_valid,
                source_type=SourceType.DIALOGUE,
                scope=scope,
                # `session`/`dia_id`/`date` are what extraction.py batches and cites on;
                # supplying them lets the identical extractor run on both corpora, so the
                # comparison isolates the corpus rather than the prompt.
                meta={"session": f"p{pi}", "dia_id": dia_id, "speaker": str(title),
                      "title": str(title), "sent_id": si, "date": date},
            ))
    return out


def _qa_item(row: dict[str, Any]) -> EvalItem | None:
    scope = scope_of(row)
    titles = list(row["context"]["title"])
    index = {t: pi for pi, t in enumerate(titles)}
    sf = row["supporting_facts"]
    evidence = []
    for title, sent_id in zip(list(sf["title"]), list(sf["sent_id"])):
        pi = index.get(title)
        if pi is None:                 # supporting fact outside the distractor set
            continue
        evidence.append(f"{scope}/p{pi}:s{int(sent_id)}")
    answer = str(row["answer"]).strip()
    if not answer:
        return None
    return EvalItem(
        qid=f"{scope}/q",
        question=str(row["question"]).strip(),
        answer=answer,
        evidence=tuple(evidence),
        # Numeric category kept for interface compatibility with LoCoMo's codes;
        # 1 = multi-hop (bridge), 6 = comparison, which LoCoMo does not use.
        category=1 if row["type"] == "bridge" else 6,
        scope=scope,
        meta={"type": str(row["type"]), "level": str(row["level"])},
    )


def load_slice(slice_name: str, n_items: int, seed: int = 0) -> list[EvalItem]:
    """Seeded sample of `n_items` questions of the requested type.

    Every question is its own memory partition, so there is nothing to stratify over --
    a plain seeded sample is already balanced across scopes by construction.
    """
    if slice_name not in SLICES:
        raise KeyError(f"unknown slice {slice_name!r}; known: {sorted(SLICES)}")
    types = SLICES[slice_name]
    pool = [r for r in load_hotpot() if str(r["type"]) in types]
    items = [it for it in (_qa_item(r) for r in pool) if it is not None]
    random.Random(seed).shuffle(items)
    picked = items[:n_items]
    picked.sort(key=lambda it: it.qid)
    return picked


def rows_for(slice_name: str, n_items: int, seed: int = 0) -> list[dict[str, Any]]:
    """The raw rows behind `load_slice`, in the same order.

    Ordering matters: stores are expensive to build, and matching `load_slice`'s order
    means an interrupted build leaves a usable prefix -- the first K stores are exactly
    the ones a run with `n_items=K` will ask for.
    """
    order = [it.scope for it in load_slice(slice_name, n_items, seed)]
    rank = {scope: i for i, scope in enumerate(order)}
    rows = [r for r in load_hotpot() if scope_of(r) in rank]
    rows.sort(key=lambda r: rank[scope_of(r)])
    return rows


def slice_stats(slice_name: str) -> dict[str, Any]:
    types = SLICES[slice_name]
    n = sum(1 for r in load_hotpot() if str(r["type"]) in types)
    return {"slice": slice_name, "types": types, "total_available": n}
