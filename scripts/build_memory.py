"""Build the per-conversation memory stores: episodes + extracted KG edges + corpus rho.

    python scripts/build_memory.py [--scopes conv-26 conv-30] [--limit N]

Extraction calls the utility model once per session batch and is disk-cached, so re-runs
are free. Corpus rho is computed by the trust gate's scorer in ingestion order but is not
gated: transcript facts are trusted by construction; the gate governs agent and injected
writes.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from debategraph.config import load_config
from debategraph.data_slices.locomo import conversation_episodes, load_locomo
from debategraph.experiment import STORE_DIR, store_path
from debategraph.extraction import extract_edges
from debategraph.llm import LLMClient, load_dotenv
from debategraph.store import MemoryStore
from debategraph.trust import TrustGate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--scopes", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=None,
                    help="max conversations to build")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    load_dotenv()
    cfg = load_config(args.config)
    llm = LLMClient(cfg.llm)
    STORE_DIR.mkdir(parents=True, exist_ok=True)

    samples = load_locomo()
    if args.scopes:
        samples = [s for s in samples if s["sample_id"] in set(args.scopes)]
    if args.limit:
        samples = samples[:args.limit]

    for sample in samples:
        scope = sample["sample_id"]
        path = store_path(scope)
        if path.exists() and not args.force:
            st = MemoryStore.load(path, scope)
            print(f"{scope}: exists ({len(st.episodes)} episodes, {len(st.edges)} edges)")
            continue

        episodes = conversation_episodes(sample)
        edges = extract_edges(episodes, llm, model=cfg.llm.utility_model,
                              workers=cfg.llm.workers)

        store = MemoryStore(scope)
        for ep in episodes:
            store.episodes[ep.episode_id] = ep

        # Corpus rho. Every edge is scored against the *complete* graph minus itself, so
        # corpus scores and runtime candidate scores come from the same distribution and
        # the gate's running median is a meaningful bar. (Scoring incrementally against a
        # growing graph makes corpus rho systematically low -- measured median 0.20
        # against a candidate median of 0.53 -- and no threshold drawn from it can
        # separate anything. See results/gate_calibration.json.)
        gate = TrustGate(cfg.trust)
        for e in edges:
            store.add_edge(e)
        scores = {e.edge_id: gate.score(store, e,
                                        exclude=frozenset({e.edge_id})).rho
                  for e in sorted(edges, key=lambda e: e.edge_id)}
        for eid, rho in scores.items():
            store.set_trust(eid, rho)

        store.save(path)
        print(f"{scope}: {len(episodes)} episodes, {len(edges)} edges -> {path.name}  "
              f"(llm calls={llm.calls}, cache hits={llm.cache_hits})")


if __name__ == "__main__":
    main()
