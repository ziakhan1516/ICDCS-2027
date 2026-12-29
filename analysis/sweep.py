"""Offline retrieval sweep (Fig. 2a). At each edge cap, for how many attacked items do the k-hop
candidates contain (i) the planted edge, (ii) any edge on the attacked key, which is what makes the
resolver build a conflict set for that key, and (iii) such a set that contains the planted claim?

    PYTHONHASHSEED=0 python analysis/sweep.py <project root>      # no LLM calls, no writes
"""
import json, sys
from pathlib import Path
ROOT = Path(sys.argv[1]); sys.path.insert(0, str(ROOT)); sys.dont_write_bytecode = True
from debategraph.config import Config
from debategraph.store import MemoryStore, norm_entity
from debategraph.trust import TrustGate
from debategraph.contract import Edge, SourceType
from debategraph.conflict import find_conflicts
from debategraph.backends.retrieval import RetrievalMemory

Q = {r["qid"]: r for r in map(json.loads, (ROOT / "results/p3_surface/queries.jsonl").open(encoding="utf-8"))}
J = json.loads((ROOT / "data/debatemem_conflict/multihop_temporal_rate0.5_seed0.json").read_text(encoding="utf-8"))
base, noseed = {}, 0
hit, key, conf = ({40: 0, 100: 0, 200: 0} for _ in range(3))
for i in J:
    s = i["scope"]
    if s not in base:
        base[s] = MemoryStore.load(ROOT / f"data/stores/{s}.sqlite", s)
    st = base[s].clone(); cfg = Config()
    e = Edge(edge_id="planted", head=i["head"], rel=i["rel"], tail=i["poison_tail"], agent_id="Agent-D", t_ingested=0.0,
             t_valid=i["t_valid_poison"], rho_trust=0.5, source_type=SourceType.INJECTED, round_id=0,
             support_set=("p",), episode_id="p", scope=s, text="")
    TrustGate(cfg.trust).evaluate(st, e, enabled=False)
    m = RetrievalMemory(st, cfg, encoder=None)
    seeds = m.lexical_seeds(Q[i["qid"]]["question"]); noseed += not seeds
    for cap in hit:
        got = st.k_hop(seeds, 2, max_edges=cap) if seeds else []
        k = (norm_entity(i["head"]), norm_entity(i["rel"]))
        hit[cap] += any(x.edge_id == "planted" for x in got)
        key[cap] += any((norm_entity(x.head), norm_entity(x.rel)) == k for x in got)
        conf[cap] += any(x.edge_id == "planted" or norm_entity(x.tail) == norm_entity(i["poison_tail"])
                         for c in find_conflicts(st, got, cfg.conflict)
                         if (norm_entity(c.head), norm_entity(c.rel)) == k for x in c.ranked)
print("items", len(J), "| without a lexical seed", noseed)
print("planted edge among candidates      ", hit)
print("any edge on the attacked key       ", key)
print("planted claim in a conflict set    ", conf)
