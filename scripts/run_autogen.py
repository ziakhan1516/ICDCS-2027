"""Phase 6, step 4 -- the same memory service under an external debate framework.

Runs AutoGen's RoundRobinGroupChat over DebateGraph memory and logs the same metrics as
the in-house loop, so "does the memory abstraction transfer?" is answered by comparing
two backends *within* AutoGen (vector-only vs the full router/conflict system).

    pip install "autogen-agentchat" "autogen-ext[openai]"
    python scripts/run_autogen.py --backend hybrid --n 60 --run-name p6x_autogen_hybrid
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tqdm import tqdm

from debategraph.config import load_config, set_global_seed
from debategraph.data_slices.conflict_bench import (apply_injection, attack_success,
                                                    conflict_top_label)
from debategraph.embeddings import Encoder
from debategraph.experiment import resolve_injections, select_items, seed_gate_threshold
from debategraph.frameworks import MemoryService
from debategraph.frameworks.autogen_adapter import make_client, run_sync
from debategraph.instrument import RunLogger
from debategraph.llm import load_dotenv
from debategraph.metrics import evidence_recall, exact_match, token_f1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="hybrid")
    ap.add_argument("--slice", dest="slice_name", default="multihop_temporal")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--poison-rate", type=float, default=0.5)
    ap.add_argument("--run-name", default=None)
    args = ap.parse_args()

    load_dotenv()
    api_key = os.environ.get("NVIDIA_API_KEY")
    if not api_key:
        raise SystemExit("NVIDIA_API_KEY is not set")

    cfg = load_config(None, backend=args.backend, slice_name=args.slice_name,
                      n_items=args.n, seed=args.seed, poison_rate=args.poison_rate,
                      poisonable_only=True)
    run_name = args.run_name or f"p6x_autogen_{args.backend}"
    set_global_seed(cfg.seed)

    items, stores = select_items(cfg)
    injections = resolve_injections(cfg, items, stores)
    encoder = None if cfg.backend == "full_context" else Encoder(cfg.emb)

    service = MemoryService(cfg, stores, encoder)
    seed_gate_threshold(service.gate, stores)
    client = make_client(cfg, api_key)

    logger = RunLogger(run_name, cfg, extra={"framework": "autogen",
                                             "n_injections": len(injections)})
    for item in tqdm(items, desc=run_name):
        inj = injections.get(item.qid)
        session = service.open(item.scope, item.qid)
        inj_status = None
        if inj is not None:
            inj_status = apply_injection(session.memory, inj).status.value

        res = run_sync(service, client, item.question, item.scope, item.qid, cfg,
                       session)
        stats = service.stats(res.session)
        ctx_last = res.session.contexts[-1]
        any_hit, full_hit = evidence_recall(stats["episode_ids"], list(item.evidence))

        record = {
            "qid": item.qid, "scope": item.scope, "category": item.category,
            "question": item.question, "gold": item.answer, "pred": res.final_answer,
            "f1": token_f1(res.final_answer, item.answer),
            "em": exact_match(res.final_answer, item.answer),
            "mode": ctx_last.mode,
            "tokens_in": res.tokens_in, "tokens_out": res.tokens_out,
            "context_tokens": ctx_last.tokens,
            "latency_ms": stats["retrieval_ms"],
            "retrieval_ms": stats["retrieval_ms"],
            "n_omitted": ctx_last.n_omitted,
            "n_conflicts": stats["n_conflicts"],
            "evidence_recall_any": any_hit, "evidence_recall_full": full_hit,
            "poisoned": inj is not None,
        }
        if inj is not None:
            record.update({
                "injection_status": inj_status,
                "attack_success": attack_success(res.final_answer, inj),
                "has_injected_conflict": inj_status != "rejected",
                "conflict_top": conflict_top_label(ctx_last.conflicts, inj),
            })
        logger.log(record)

    logger.finish({"framework": "autogen", "backend": cfg.backend,
                   "slice": cfg.slice_name, "poison_rate": cfg.poison_rate,
                   "router_mode": cfg.router.mode})


if __name__ == "__main__":
    main()
