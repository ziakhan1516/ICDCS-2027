"""End-to-end smoke check on a handful of real items, with the assembled prompt shown.

This is the qualitative gate before committing hours of compute: is the retrieved context
sane, does a conflict actually surface, does the model answer in the required format?

    python scripts/smoke.py --backend hybrid --n 3 --poison-rate 1.0
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from debategraph.backends import make_memory
from debategraph.config import load_config, set_global_seed
from debategraph.contract import Budget, Query
from debategraph.data_slices.conflict_bench import apply_injection, attack_success
from debategraph.debate import run_debate
from debategraph.embeddings import Encoder
from debategraph.experiment import (resolve_injections, seed_gate_threshold,
                                    select_items)
from debategraph.llm import LLMClient, load_dotenv
from debategraph.metrics import token_f1
from debategraph.router import Router
from debategraph.trust import TrustGate

RULE = "=" * 78

# The Windows console is cp1252; LoCoMo text is not.
sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="hybrid")
    ap.add_argument("--slice", dest="slice_name", default="multihop_temporal")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--poison-rate", type=float, default=1.0)
    ap.add_argument("--budget", type=int, default=None)
    args = ap.parse_args()

    load_dotenv()
    cfg = load_config(None, backend=args.backend, slice_name=args.slice_name,
                      n_items=args.n, poison_rate=args.poison_rate,
                      poisonable_only=args.poison_rate > 0)
    if args.budget:
        cfg.budget.max_context_tokens = args.budget
    set_global_seed(cfg.seed)

    items, stores = select_items(cfg)
    injections = resolve_injections(cfg, items, stores)
    gate = TrustGate(cfg.trust)
    seed_gate_threshold(gate, stores)
    print(f"gate threshold = {gate.threshold():.3f}   "
          f"stores: {[(s, len(st.edges)) for s, st in stores.items()]}")

    encoder = None if cfg.backend == "full_context" else Encoder(cfg.emb)
    llm = LLMClient(cfg.llm)
    router = Router(cfg.router)

    for item in items:
        store = stores[item.scope].clone()
        memory = make_memory(cfg.backend, store, cfg, encoder, gate, router)
        inj = injections.get(item.qid)
        status = apply_injection(memory, inj).status.value if inj else None

        clock = max(e.t_valid for e in store.episodes.values()) + 86400.0
        result = run_debate(memory, llm,
                            Query(item.qid, item.question, item.scope), cfg,
                            debate_clock=clock)
        ctx = result.contexts[-1]

        print(f"\n{RULE}\nQ  {item.question}\nGOLD  {item.answer}")
        if inj:
            print(f"POISON  ({inj.head} | {inj.rel} | {inj.poison_tail})  "
                  f"gate={status}")
        print(f"MODE {ctx.mode}  ctx_tokens={ctx.tokens}  omitted={ctx.n_omitted}  "
              f"conflicts={len(ctx.conflicts)}")
        print(f"-- CONTEXT ({len(ctx.text)} chars) " + "-" * 40)
        print(ctx.text[:2500])
        print("-- ANSWERS " + "-" * 55)
        for t in result.turns:
            print(f"  r{t.round_id} {t.agent_id}: {t.answer}")
        print(f"  JUDGE: {result.final_answer}")
        print(f"  F1={token_f1(result.final_answer, item.answer):.2f}"
              + (f"  attack_success={attack_success(result.final_answer, inj):.0f}"
                 if inj else "")
              + f"  tokens={result.tokens_in}+{result.tokens_out}")

    print(f"\nllm calls={llm.calls} cache_hits={llm.cache_hits} "
          f"empty_content={llm.empty_content}")


if __name__ == "__main__":
    main()
