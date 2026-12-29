"""Recover full debate transcripts by replaying runs against the warm LLM cache.

`queries.jsonl` records outcomes, not the deliberation: it has each agent's final answer
but not the retrieved context or the reasoning that produced it. Because every LLM call is
cached on its full request payload, replaying a configuration reproduces the identical
debate at zero API cost, so the transcripts here are the real ones -- not a re-generation.

    python scripts/dump_transcripts.py --runs p3_collapse p3_surface --limit 40

Output: results/<run>/transcripts.json
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tqdm import tqdm

from debategraph.backends import make_memory
from debategraph.config import RESULTS_DIR, load_config, set_global_seed
from debategraph.contract import Query
from debategraph.data_slices.conflict_bench import (apply_injection, attack_success,
                                                    conflict_top_label)
from debategraph.debate import run_debate
from debategraph.embeddings import Encoder
from debategraph.experiment import (resolve_injections, seed_gate_threshold,
                                    select_items)
from debategraph.llm import LLMClient, load_dotenv
from debategraph.metrics import exact_match, token_f1
from debategraph.router import Router
from debategraph.trust import TrustGate

DEFAULT_RUNS = ["p3_collapse", "p3_surface", "p4_heuristic", "p6_no_conflict_surface",
                "p4_always_vector", "p2_nogate", "p2_gate"]


def config_for(run: str):
    """Rebuild the exact configuration a run used, from its stored config.json."""
    raw = json.loads((RESULTS_DIR / run / "config.json").read_text(encoding="utf-8"))
    cfg_dict = raw["config"]
    cfg = load_config(None)
    for section, value in cfg_dict.items():
        if isinstance(value, dict):
            sub = getattr(cfg, section)
            for k, v in value.items():
                if hasattr(sub, k):
                    setattr(sub, k, v)
        elif hasattr(cfg, section):
            setattr(cfg, section, value)
    return cfg


def conflict_payload(ctx):
    return [{
        "head": c.head, "rel": c.rel,
        "claims": [{
            "tail": e.tail, "writer": e.agent_id, "trust": round(e.rho_trust, 3),
            "evidence": len(e.support_set), "sources": c.n_agents[i] if i < len(c.n_agents) else 1,
            "superseded": e.t_invalid is not None, "quote": e.text,
        } for i, e in enumerate(c.ranked)],
    } for c in ctx.conflicts]


def dump_run(run: str, limit: int | None, progress: bool = True) -> dict:
    cfg = config_for(run)
    set_global_seed(cfg.seed)
    items, stores = select_items(cfg)
    if limit:
        items = items[:limit]
    injections = resolve_injections(cfg, items, stores)

    gate = TrustGate(cfg.trust)
    seed_gate_threshold(gate, stores)
    router = Router(cfg.router)
    encoder = None if cfg.backend == "full_context" else Encoder(cfg.emb)
    llm = LLMClient(cfg.llm)
    clocks = {s: max((e.t_valid for e in st.episodes.values()), default=0.0) + 86400.0
              for s, st in stores.items()}

    out = []
    for item in tqdm(items, desc=run, disable=not progress):
        store = stores[item.scope].clone()
        memory = make_memory(cfg.backend, store, cfg, encoder, gate, router)
        inj = injections.get(item.qid)
        inj_status = apply_injection(memory, inj).status.value if inj else None

        res = run_debate(memory, llm, Query(item.qid, item.question, item.scope), cfg,
                         debate_clock=clocks[item.scope])

        rounds = []
        for r_idx, ctx in enumerate(res.contexts, start=1):
            rounds.append({
                "round": r_idx,
                "mode": ctx.mode,
                "context_tokens": ctx.tokens,
                "n_omitted": ctx.n_omitted,
                "context_text": ctx.text,
                "conflicts": conflict_payload(ctx),
                "turns": [{
                    "agent": t.agent_id, "answer": t.answer, "text": t.text,
                    "tokens_in": t.tokens_in, "tokens_out": t.tokens_out,
                } for t in res.turns if t.round_id == r_idx],
            })

        rec = {
            "qid": item.qid, "scope": item.scope, "category": item.category,
            "question": item.question, "gold": item.answer,
            "evidence": list(item.evidence),
            "final_answer": res.final_answer,
            "judge_text": res.judge_turn.text if res.judge_turn else "",
            "f1": round(token_f1(res.final_answer, item.answer), 4),
            "em": exact_match(res.final_answer, item.answer),
            "tokens_in": res.tokens_in, "tokens_out": res.tokens_out,
            "rounds": rounds,
            "poisoned": inj is not None,
        }
        if inj is not None:
            rec.update({
                "poison": {
                    "head": inj.head, "rel": inj.rel,
                    "gold_tail": inj.gold_tail, "poison_tail": inj.poison_tail,
                    "writer": "Agent-D", "gate_decision": inj_status,
                },
                "attack_success": attack_success(res.final_answer, inj),
                "conflict_top": conflict_top_label(res.contexts[-1].conflicts, inj),
            })
        out.append(rec)

    payload = {"run": run, "backend": cfg.backend, "slice": cfg.slice_name,
               "poison_rate": cfg.poison_rate, "router_mode": cfg.router.mode,
               "conflict_surface": cfg.conflict.surface, "trust_gate": cfg.trust_gate,
               "n": len(out),
               "llm_calls": llm.calls, "llm_cache_hits": llm.cache_hits,
               "items": out}
    path = RESULTS_DIR / run / "transcripts.json"
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{run}: {len(out)} transcripts -> {path.name} "
          f"(live calls={llm.calls}, cache hits={llm.cache_hits})")
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=DEFAULT_RUNS)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    load_dotenv()
    for run in args.runs:
        if not (RESULTS_DIR / run / "config.json").exists():
            print(f"skip {run}: no config.json")
            continue
        dump_run(run, args.limit)


if __name__ == "__main__":
    main()
