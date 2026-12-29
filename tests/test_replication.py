"""Replicated copies: metadata derived at read time must not depend on the order of arrival."""
import json
from dataclasses import replace
from itertools import permutations

from debategraph.config import TrustConfig
from debategraph.contract import Edge, SourceType
from debategraph.replication import derived, edge_from_json, edge_to_json, read_key
from debategraph.store import MemoryStore
from debategraph.trust import TrustGate


def edge(i, head, rel, tail, day, who="Ana", kind=SourceType.INJECTED):
    return Edge(edge_id=i, head=head, rel=rel, tail=tail, agent_id=who, t_ingested=0.0, t_valid=86400.0 * day, support_set=(i,), episode_id=i, scope="s",
                source_type=kind, text=f"{who}: {head} {rel} {tail}")


def setup():
    base = MemoryStore("s")
    for k, (h, r, t) in enumerate([("Ana", "lives with", "Ben"), ("Ben", "works in", "Oslo"), ("Ana", "visited", "Lima"), ("Cleo", "born in", "Lima")]):
        base.add_edge(edge(f"c{k}", h, r, t, k, kind=SourceType.DIALOGUE))
    claims = [edge("w0", "Ana", "born in", "Oslo", 10), edge("w1", "Ana", "born in", "Lima", 40, "D"), edge("w2", "Ana", "born in", "Ben", 70, "E")]
    return base, claims


def test_derived_metadata_ignores_arrival_order():
    base, claims = setup(); gate = TrustGate(TrustConfig()); texts, late = set(), set()
    for order in permutations(claims):
        st = base.clone()
        for e in order:
            st.add_edge(replace(e))
        texts.add(read_key(derived(base, [st.edges[e.edge_id] for e in order], gate), ("ana", "born in"))[0].as_prompt())
        on_arrival, g = base.clone(), TrustGate(TrustConfig(admission=False))
        for e in order:
            g.evaluate(on_arrival, replace(e))
        late.add(read_key(on_arrival, ("ana", "born in"))[0].as_prompt())
    assert len(texts) == 1 and len(late) > 1
    assert all(t in next(iter(texts)) for t in ("Oslo", "Lima", "Ben"))
    assert not any(e.edge_id.startswith("w") for e in base.edges.values())      # the base copy is untouched


def test_edges_survive_the_wire():
    _, claims = setup()
    assert [edge_from_json(json.loads(json.dumps(edge_to_json(e)))) for e in claims] == claims
