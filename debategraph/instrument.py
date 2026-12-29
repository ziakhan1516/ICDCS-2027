"""Per-query and per-run instrumentation (wired in from Phase 0, line one).

Each run writes three files under results/<run_name>/:
    config.json    the exact resolved configuration
    queries.jsonl  one record per evaluation item
    summary.json   the aggregated metric table
"""
from __future__ import annotations

import json
import platform
import subprocess
import sys
import threading
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

from .config import RESULTS_DIR, Config
from .metrics import aggregate


def _json_default(o: Any):
    if is_dataclass(o):
        return asdict(o)
    if isinstance(o, (set, tuple)):
        return list(o)
    return str(o)


def environment_stamp() -> dict[str, Any]:
    try:
        import torch

        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:
        gpu = "unknown"
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "gpu": gpu,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


class RunLogger:
    def __init__(self, run_name: str, cfg: Config, extra: dict[str, Any] | None = None):
        self.dir = RESULTS_DIR / run_name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.records: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._t0 = time.perf_counter()
        (self.dir / "config.json").write_text(
            json.dumps({"config": cfg.to_dict(), "env": environment_stamp(),
                        "extra": extra or {}}, indent=2, default=_json_default),
            encoding="utf-8")
        self._fh = (self.dir / "queries.jsonl").open("w", encoding="utf-8")

    def log(self, record: dict[str, Any]) -> None:
        with self._lock:
            self.records.append(record)
            self._fh.write(json.dumps(record, ensure_ascii=False,
                                      default=_json_default) + "\n")
            self._fh.flush()

    def finish(self, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        summary = aggregate(self.records)
        summary["wall_seconds"] = time.perf_counter() - self._t0
        summary.update(extra or {})
        (self.dir / "summary.json").write_text(
            json.dumps(summary, indent=2, default=_json_default), encoding="utf-8")
        self._fh.close()
        return summary


def load_summary(run_name: str) -> dict[str, Any]:
    return json.loads((RESULTS_DIR / run_name / "summary.json").read_text(encoding="utf-8"))


def load_records(run_name: str) -> list[dict[str, Any]]:
    path = RESULTS_DIR / run_name / "queries.jsonl"
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln]
