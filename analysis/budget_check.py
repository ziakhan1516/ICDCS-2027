"""Are conflict sets cut by the limit of three sets or by the token budget, and what do they displace?

    python -X utf8 analysis/budget_check.py . > analysis/budget_check.txt     # no model calls

Rebuilds the first-round prompts of the surface arm on both backends. A set is packed whole or not
at all, so "packed" means that every claim of the set is in the prompt.
"""
import copy
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve()


def check(run):
    sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
    import numpy as np
    import run_grid as G
    from debategraph.backends import make_memory
    from debategraph.backends.retrieval import _short
    from debategraph.config import load_config
    from debategraph.contract import Budget, Query, count_tokens
    from debategraph.data_slices.conflict_bench import apply_injection
    from debategraph.embeddings import Encoder
    from debategraph.experiment import resolve_injection_groups, select_items
    from debategraph.store import norm_entity as N

    over = {n: o for n, _, o in G.GRID + G.CONTROLS + G.MATCHED}[run]
    cfg = load_config(None, run_name=run, n_items=122, seed=0, **over)
    encoder = Encoder(cfg.emb); items, stores = select_items(cfg); inj = resolve_injection_groups(cfg, items, stores)
    unlimited, plain = copy.deepcopy(cfg), copy.deepcopy(cfg)
    unlimited.conflict.max_conflict_sets = 10 ** 6; plain.conflict.presentation = "unresolved"
    out = []
    for it in items:
        j = inj[it.qid][0]; key = (N(j.head), N(j.rel)); q = Query(qid=it.qid, text=it.question, scope=it.scope); ctx = []
        for c in (cfg, unlimited, plain):
            m = make_memory(c.backend, stores[it.scope].clone(), c, encoder)
            apply_injection(m, j); m.snapshot(1); ctx.append(m.read(q, Budget(cfg.budget.max_context_tokens)))
        a, b, u = ctx; own = lambda c: (N(c.head), N(c.rel)) == key
        whole = [c.as_prompt() in a.text for c in a.conflicts]
        gold = lambda x: {e for e in it.evidence if e in m.store.episodes and _short(m.store.episodes[e].text) in x.text}
        out.append((len(b.conflicts) > 3, any(map(own, b.conflicts)), any(map(own, a.conflicts)), len(a.conflicts), sum(whole),
                    sum(count_tokens(c.as_prompt()) for c, w in zip(a.conflicts, whole) if w), bool(gold(u) - gold(a)), bool(gold(a) - gold(u))))
    x = np.array(out, float); t = x.sum(0).astype(int)
    print(f"{run}: {len(out)} items\n  more than three contested keys: {t[0]} items\n  attacked key contested: {t[1]} items, still there after the limit of three: {t[2]}\n"
          f"  sets kept {t[3]}, packed whole {t[4]}\n  tokens used by sets: mean {x[:, 5].mean():.0f}, max {t[5] and int(x[:, 5].max())} of {cfg.budget.max_context_tokens}\n"
          f"  gold-evidence turns against no resolver: {t[6]} items lose one, {t[7]} gain one")


if __name__ == "__main__":
    if len(sys.argv) > 2:
        check(sys.argv[2])
    else:
        env = dict(os.environ, PYTHONHASHSEED="0")
        jobs = [subprocess.Popen([sys.executable, "-X", "utf8", "-B", __file__, str(ROOT), r], env=env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8")
                for r in ("r_surface", "v_surface")]
        for j in jobs:
            print(j.communicate()[0].strip())
