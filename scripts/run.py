"""Run one experiment configuration.

    python scripts/run.py --backend vector --slice multihop_temporal --n 100 \
                          --run-name p1_vector_mh
    python scripts/run.py --config configs/full_context.yaml --set router.lam=2.0
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from debategraph.config import load_config
from debategraph.embeddings import Encoder
from debategraph.experiment import run_experiment
from debategraph.llm import LLMClient, StubLLM, load_dotenv


def parse_value(v: str):
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    if v.lower() in ("true", "false"):
        return v.lower() == "true"
    return v


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--backend", default=None)
    ap.add_argument("--slice", dest="slice_name", default=None)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--poison-rate", type=float, default=None)
    ap.add_argument("--budget", type=int, default=None)
    ap.add_argument("--set", action="append", default=[],
                    metavar="dotted.key=value", help="config override")
    ap.add_argument("--dry-run", action="store_true",
                    help="use the offline StubLLM (plumbing check, no API calls)")
    return ap


def config_from_args(args) -> "object":
    overrides = {}
    for item in args.set:
        k, v = item.split("=", 1)
        overrides[k] = parse_value(v)
    for cli, key in (("backend", "backend"), ("slice_name", "slice_name"),
                     ("seed", "seed"), ("poison_rate", "poison_rate")):
        val = getattr(args, cli)
        if val is not None:
            overrides[key] = val
    if args.n is not None:
        overrides["n_items"] = args.n
    if args.budget is not None:
        overrides["budget.max_context_tokens"] = args.budget
    return load_config(args.config, **overrides)


def main() -> None:
    args = build_parser().parse_args()
    load_dotenv()
    cfg = config_from_args(args)
    run_name = args.run_name or cfg.run_name

    llm = StubLLM(cfg.llm) if args.dry_run else LLMClient(cfg.llm)
    encoder = None if cfg.backend == "full_context" else Encoder(cfg.emb)
    run_experiment(cfg, llm, encoder, run_name)


if __name__ == "__main__":
    main()
