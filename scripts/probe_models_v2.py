"""Probe the full model roster: which models serve, and how fast under a real debate load.

Everything goes through `LLMClient`, not a raw OpenAI client, so the probe exercises the
same allowlist, per-model parameter pins and reasoning switches the experiments will use.
A probe that bypasses those measures a request the runs never make: the first version of
this script did exactly that and reported deepseek-flash at 37 min/item because hidden
thinking was still on.

    python scripts/probe_models_v2.py            # reachability + short-prompt latency
    python scripts/probe_models_v2.py --load     # also time a debate-sized call
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from debategraph.config import RESULTS_DIR, load_config
from debategraph.llm import ALLOWED_MODELS, MODEL_EXTRA, MODEL_PARAMS, LLMClient, load_dotenv

SHORT = [{"role": "system", "content": "Answer in one short sentence."},
         {"role": "user", "content": "Name one colour and stop."}]

# Roughly the shape of a real debate turn: long context in, bounded answer out.
_CTX = ("Memory retrieved via mode=hopk (budget 1500 tokens):\n"
        + "\n".join(f"[0{i} May 2023] (Person{i} | said | thing number {i}) "
                    f"(writer=Person{i}, trust=0.5) :: filler line {i} " + "x " * 20
                    for i in range(1, 45)))
LOAD = [{"role": "system", "content": "You are an agent in a 3-agent debate. Reply as:\n"
                                      "REASONING: <two sentences>\nANSWER: <short>"},
        {"role": "user", "content": _CTX + "\n\nQUESTION: what did Person7 say?"}]


def timed(llm, model, messages, max_tokens):
    t0 = time.perf_counter()
    r = llm.chat(messages, model=model, max_tokens=max_tokens)
    return time.perf_counter() - t0, r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--load", action="store_true", help="time a debate-sized prompt too")
    ap.add_argument("--parallel", type=int, default=4, help="0 to skip throughput")
    ap.add_argument("--models", nargs="*", default=list(ALLOWED_MODELS))
    args = ap.parse_args()

    load_dotenv()
    cfg = load_config(None)
    # Cache off: we are measuring the endpoint, not the disk.
    llm = LLMClient(replace(cfg.llm, cache=False))

    out = {}
    for m in args.models:
        row = {"model": m, "params_pinned": MODEL_PARAMS.get(m, {}),
               "extra_body": MODEL_EXTRA.get(m, {})}
        try:
            dt, r = timed(llm, m, SHORT, 64)
            row.update(reachable=True, short_s=round(dt, 1),
                       sample=r.text.strip()[:50])
            print(f"  OK    {m:<38} {dt:7.1f}s  {r.text.strip()[:34]!r}")
        except Exception as e:
            row.update(reachable=False, error=f"{type(e).__name__}: {str(e)[:150]}")
            print(f"  FAIL  {m:<38} {str(e)[:90]}")
            out[m] = row
            continue

        if args.load:
            try:
                dt, r = timed(llm, m, LOAD, 900)
                # 7 calls per item, costed sequentially. The debate does run a round's
                # agents concurrently, but the throughput probe below shows 4-way
                # concurrency *lowers* total throughput on three of these four endpoints,
                # so they serialise anyway and the optimistic 3-call estimate is wrong.
                row.update(load_s=round(dt, 1), load_in=r.tokens_in,
                           load_out=r.tokens_out,
                           est_min_per_item=round(dt * 7 / 60, 1))
                print(f"        load {dt:7.1f}s  ({r.tokens_in} in, {r.tokens_out} out)"
                      f"  ~{dt*3/60:.1f} min/item")
            except Exception as e:
                row["load_error"] = f"{type(e).__name__}: {str(e)[:150]}"
                print(f"        load FAILED  {str(e)[:80]}")
        out[m] = row

    if args.parallel:
        print(f"\n  throughput at {args.parallel}-way concurrency")
        for m, row in out.items():
            if not row.get("reachable"):
                continue
            try:
                t0 = time.perf_counter()
                with ThreadPoolExecutor(max_workers=args.parallel) as p:
                    list(p.map(lambda _: llm.chat(SHORT, model=m, max_tokens=64),
                               range(args.parallel)))
                wall = time.perf_counter() - t0
                row["rps"] = round(args.parallel / wall, 4)
                print(f"    {m:<38} {args.parallel/wall:8.4f} req/s")
            except Exception as e:
                row["rps_error"] = str(e)[:120]
                print(f"    {m:<38} FAILED")

    path = RESULTS_DIR / "model_probe_v2.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nwrote {path}")

    ok = [m for m, r in out.items() if r.get("reachable")]
    print(f"\nreachable: {len(ok)}/{len(out)}")
    for m in ok:
        e = out[m]
        if "est_min_per_item" in e:
            print(f"  {m:<38} ~{e['est_min_per_item']:5.1f} min/item"
                  f"  -> 122 items x 2 arms = {e['est_min_per_item']*244/60:6.1f} h")


if __name__ == "__main__":
    main()
