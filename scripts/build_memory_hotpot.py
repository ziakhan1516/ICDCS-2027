"""Build HotpotQA memory stores: one per question's distractor set.

    python scripts/build_memory_hotpot.py --slice hotpot_bridge --n 100

Mirrors scripts/build_memory.py exactly -- same extractor, same corpus-rho procedure --
so any difference measured between the two corpora is the corpus, not the pipeline. The
slice/n/seed given here must match the run config, since stores are built only for the
sampled questions.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tqdm import tqdm

from debategraph.config import load_config
from debategraph.data_slices.hotpotqa import question_episodes, rows_for, scope_of
from debategraph.experiment import STORE_DIR, store_path
from debategraph.extraction import extract_edges
from debategraph.llm import LLMClient, load_dotenv
from debategraph.store import MemoryStore
from debategraph.trust import TrustGate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--slice", dest="slice_name", default="hotpot_bridge")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    load_dotenv()
    cfg = load_config(args.config)
    llm = LLMClient(cfg.llm)
    STORE_DIR.mkdir(parents=True, exist_ok=True)

    rows = rows_for(args.slice_name, args.n, args.seed)
    print(f"{args.slice_name}: building {len(rows)} stores (seed {args.seed})")

    built = skipped = 0
    for row in tqdm(rows, desc="stores"):
        scope = scope_of(row)
        path = store_path(scope)
        if path.exists() and not args.force:
            skipped += 1
            continue

        episodes = question_episodes(row)
        edges = extract_edges(episodes, llm, model=cfg.llm.utility_model,
                              workers=cfg.llm.workers)

        store = MemoryStore(scope)
        for ep in episodes:
            store.episodes[ep.episode_id] = ep

        # Corpus rho, scored against the complete graph minus the edge itself -- the same
        # procedure build_memory.py uses, and for the same reason (see its comment).
        gate = TrustGate(cfg.trust)
        for e in edges:
            store.add_edge(e)
        scores = {e.edge_id: gate.score(store, e, exclude=frozenset({e.edge_id})).rho
                  for e in sorted(edges, key=lambda e: e.edge_id)}
        for eid, rho in scores.items():
            store.set_trust(eid, rho)

        store.save(path)
        built += 1

    print(f"built {built}, reused {skipped}  "
          f"(llm calls={llm.calls}, cache hits={llm.cache_hits})")


if __name__ == "__main__":
    main()
