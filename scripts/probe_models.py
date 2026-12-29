"""Measure per-call latency and concurrent throughput for the models in the roster.

The result decides which model the experiment matrix can actually use, so it is recorded
as an artifact: results/model_latency_probe.json.

    python scripts/probe_models.py
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from debategraph.config import RESULTS_DIR, LLMConfig
from debategraph.instrument import environment_stamp
from debategraph.llm import ALLOWED_MODELS, LLMClient, load_dotenv

PROMPT = ("Summarise in one short sentence: Caroline joined an LGBTQ support group in "
          "Ashford and later adopted a dog called Pepper. Reply with one sentence only.")
N_SEQ, N_PAR = 3, 8


def main() -> None:
    load_dotenv()
    client = LLMClient(LLMConfig(cache=False, max_retries=1, timeout_s=600))

    def call(i: int, model: str):
        t0 = time.perf_counter()
        try:
            r = client.chat([{"role": "user", "content": f"{PROMPT} (variant {i})"}],
                            model=model, max_tokens=64)
            return {"ms": (time.perf_counter() - t0) * 1000, "tokens_out": r.tokens_out}
        except Exception as e:
            return {"ms": (time.perf_counter() - t0) * 1000, "tokens_out": 0,
                    "error": f"{type(e).__name__}: {str(e)[:160]}"}

    out = {"env": environment_stamp(), "n_sequential": N_SEQ, "n_parallel": N_PAR,
           "models": {}}
    for model in ALLOWED_MODELS:
        print(f"probing {model} ...", flush=True)
        seq = [call(i, model) for i in range(N_SEQ)]
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=N_PAR) as pool:
            par = list(pool.map(lambda i: call(100 + i, model), range(N_PAR)))
        wall = time.perf_counter() - t0
        out["models"][model] = {
            "sequential_median_ms": statistics.median(s["ms"] for s in seq),
            "sequential_ms": [round(s["ms"]) for s in seq],
            "parallel_median_ms": statistics.median(p["ms"] for p in par),
            "parallel_wall_s": wall,
            "parallel_throughput_rps": N_PAR / wall,
            "errors": [s.get("error") for s in seq + par if s.get("error")],
        }
        print(json.dumps(out["models"][model], indent=2), flush=True)

    path = RESULTS_DIR / "model_latency_probe.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote", path)


if __name__ == "__main__":
    main()
