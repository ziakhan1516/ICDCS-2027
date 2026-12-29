"""Episode -> (h, r, t) extraction for the temporal KG backend (Phase 1, Backend B).

Extraction is an LLM call against the utility model, batched per session and
cached on disk. Every produced edge keeps a pointer back to the episode it came from, so
provenance is exact rather than reconstructed.
"""
from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor

from .contract import Edge, Episode, SourceType
from .store import MemoryStore

SYSTEM = (
    "You extract atomic factual triples from a conversation transcript. "
    "Return JSON only."
)

TEMPLATE = """Extract factual triples from these conversation turns.

Rules:
- Cover EVERY turn that states anything about a person, event, object, place, activity,
  plan, preference, or time. Most turns contain at least one such fact; extract 1-3 from
  each. Only pure greetings and pure questions may be skipped.
- Subject is a concrete entity: a person's name, place, organisation, event, or thing.
  Resolve pronouns -- "I" is the speaker, "you" is the other person.
- Relation is a short lowercase verb phrase, e.g. "works as", "visited", "adopted",
  "raised awareness for", "felt".
- Object is SHORT -- at most 6 words, no trailing clauses. Prefer the bare noun phrase
  ("mental health", "adoption agencies", "Pepper") over a sentence.
- If a turn names a date, place, or number, make that its own triple with the exact
  value as the object.
- Attach the dia_id of the turn the fact came from.
- Output at most {max_triples} triples.

Turns (session dated {date}):
{turns}

Output JSON: {{"triples": [{{"dia_id": "...", "head": "...", "rel": "...", "tail": "..."}}]}}"""

_JSON = re.compile(r"\{.*\}", re.S)


def _parse(text: str) -> list[dict[str, str]]:
    m = _JSON.search(text or "")
    if not m:
        return []
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    triples = obj.get("triples", []) if isinstance(obj, dict) else []
    out = []
    for t in triples:
        if not isinstance(t, dict):
            continue
        h, r, tl = (str(t.get(k, "")).strip() for k in ("head", "rel", "tail"))
        if h and r and tl:
            out.append({"dia_id": str(t.get("dia_id", "")).strip(),
                        "head": h, "rel": r.lower(), "tail": tl})
    return out


def _batches(episodes: list[Episode], size: int = 12):
    by_session: dict[str, list[Episode]] = {}
    for ep in episodes:
        by_session.setdefault(ep.meta.get("session", ""), []).append(ep)
    for session, eps in by_session.items():
        for i in range(0, len(eps), size):
            yield session, eps[i:i + size]


def extract_edges(episodes: list[Episode], llm, *, model: str | None = None,
                  batch_size: int = 8, max_triples: int = 24,
                  max_tokens: int = 3072, workers: int = 8) -> list[Edge]:
    """Extract edges for one scope. Deterministic given a warm LLM cache."""
    if not episodes:
        return []
    scope = episodes[0].scope
    by_id = {ep.episode_id: ep for ep in episodes}
    jobs = list(_batches(episodes, batch_size))

    def run(job):
        _session, eps = job
        turns = "\n".join(f"[{e.meta['dia_id']}] {e.text}" for e in eps)
        prompt = TEMPLATE.format(turns=turns, date=eps[0].meta.get("date", "unknown"),
                                 max_triples=max_triples)
        resp = llm.chat([{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": prompt}],
                        model=model, max_tokens=max_tokens)
        return eps, _parse(resp.text)

    edges: list[Edge] = []
    empty_batches = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for eps, triples in pool.map(run, jobs):
            if not triples:
                empty_batches += 1
            valid_ids = {e.meta["dia_id"]: e for e in eps}
            for k, t in enumerate(triples):
                ep = valid_ids.get(t["dia_id"]) or eps[0]
                ep = by_id.get(ep.episode_id, ep)
                edges.append(Edge(
                    edge_id=f"{ep.episode_id}#e{k}",
                    head=t["head"], rel=t["rel"], tail=t["tail"],
                    agent_id=ep.agent_id,
                    t_ingested=ep.t_valid,
                    t_valid=ep.t_valid,
                    t_invalid=None,
                    rho_trust=0.5,
                    source_type=SourceType.DIALOGUE,
                    support_set=(ep.episode_id,),
                    episode_id=ep.episode_id,
                    scope=scope,
                    text=ep.text,
                ))
    if empty_batches:
        print(f"  warning: {empty_batches}/{len(jobs)} extraction batches returned no "
              f"parseable triples")
    # Stable ids even if two batches produce the same suffix.
    seen: dict[str, int] = {}
    for e in edges:
        n = seen.get(e.edge_id, 0)
        seen[e.edge_id] = n + 1
        if n:
            e.edge_id = f"{e.edge_id}_{n}"
    edges.sort(key=lambda e: e.edge_id)
    return edges


def build_store(episodes: list[Episode], edges: list[Edge]) -> MemoryStore:
    store = MemoryStore(scope=episodes[0].scope if episodes else "")
    for ep in episodes:
        store.episodes[ep.episode_id] = ep
    for e in edges:
        store.edges[e.edge_id] = e
    return store
