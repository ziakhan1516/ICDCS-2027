"""Replicas that keep every claim and judge at read time, built for larger tests (PROTOCOL_SCALE.md).

`KeyReader` derives the marks of one key like `replication.derived`, but it does not copy the partition. It adds
the claims of the key to the shared graph, replays them and takes them out again. Over a fixed corpus the text is a
function of the set of claims, so it can be cached under that set: a new claim changes the set and thus the cache key.

A `LogReplica` only appends a write to the set of its key, acknowledges it and forwards it to its peers.
"""
from __future__ import annotations

import asyncio
import functools
import json
import random
import sys
import time
from collections import ChainMap, defaultdict
from dataclasses import replace
from pathlib import Path

from . import conflict, store as store_mod, trust
from .config import TrustConfig
from .contract import Edge, SourceType
from .replication import digest, edge_from_json, fresh_gate, key_of, read_key
from .store import MemoryStore, norm_entity
from .trust import TrustGate


class KeyStore(MemoryStore):
    """The edges of one key on top of the graph of the whole partition.

    Trust scoring and conflict detection look at the edges of one key, at the graph and at the statistics of the
    relations. This store answers all three without a copy. It shows the graph of currently valid edges, as `MemoryStore` does.
    """

    def __init__(self, reader: "KeyReader", key: tuple[str, str]):
        super().__init__(reader.scope)
        self.reader, self.key, self.undo = reader, key, []
        self.edges = {e.edge_id: e for e in reader.by_key.get(key, ())}

    def graph(self, t=None, exclude=frozenset()):
        assert t is None and not exclude
        return self.reader.g

    def relation_functionality(self):
        """The statistic of the corpus; corpus claims on this key count for their relation, as in `MemoryStore`."""
        r = self.key[1]; heads, pairs = self.reader.pairs.get(r, (set(), set()))
        own = {(norm_entity(e.head), norm_entity(e.tail)) for e in self.edges.values() if e.source_type is SourceType.DIALOGUE} - pairs
        return ChainMap({r: len(heads | {h for h, _ in own}) / (len(pairs) + len(own))}, self.reader.functionality) if own else self.reader.functionality

    def _link(self, e: Edge, on: bool):
        g, h, t = self.reader.g, norm_entity(e.head), norm_entity(e.tail)
        if on:
            g.add_edge(h, t, key=e.edge_id, edge_id=e.edge_id, rel=e.rel, rho=e.rho_trust)
        else:
            g.remove_edge(h, t, key=e.edge_id)
            g.remove_nodes_from([n for n in {h, t} if g.degree(n) == 0])

    def add_edge(self, e: Edge):
        self.edges[e.edge_id] = e; self._link(e, True); self.undo.append((e, False))

    def invalidate(self, edge_id: str, t_invalid: float) -> bool:
        e = self.edges.get(edge_id)
        if e is None or e.t_invalid is not None:
            return False
        self.edges[edge_id] = replace(e, t_invalid=t_invalid); self._link(e, False); self.undo.append((e, True))
        return True

    def close(self):
        for e, on in reversed(self.undo):
            self._link(e, on)
        self.undo.clear()


class KeyReader:
    def __init__(self, base: MemoryStore, seeded: TrustGate):
        self.scope, self.seeded, self.cfg = base.scope, seeded, TrustConfig(admission=False)
        self.g, self.by_key, self.functionality = base.graph().copy(), base.edges_by_key(), base.relation_functionality()
        self.pairs: dict[str, tuple[set, set]] = {}
        for (h, r), E in self.by_key.items():
            for e in E:
                if e.source_type is SourceType.DIALOGUE:
                    H, P = self.pairs.setdefault(r, (set(), set())); H.add(h); P.add((h, norm_entity(e.tail)))
        self.cache: dict[tuple, str] = {}

    def replay(self, key: tuple[str, str], claims: list[Edge], ranks=("default",)):
        """The conflict set of the key under each ranking, with marks derived from the claims alone."""
        st, gate = KeyStore(self, key), fresh_gate(self.seeded, self.cfg)
        try:
            for e in sorted(claims, key=lambda e: (e.t_valid, e.edge_id)):
                gate.evaluate(st, replace(e, t_invalid=None))
            return [read_key(st, key, r) for r in ranks]
        finally:
            st.close()

    def text(self, key: tuple[str, str], claims: dict[str, Edge]) -> str:
        """What a surfacing read returns for the key, cached under the set of claims."""
        k = (key, frozenset(claims)); hit = self.cache.get(k)
        if hit is None:
            (c, E), = self.replay(key, list(claims.values()))
            hit = self.cache[k] = c.as_prompt() if c else "\n".join(sorted(e.text for e in E))
        return hit


class LogReplica:
    def __init__(self, rid: int, spec: dict):
        self.rid, self.spec, self.rng = rid, spec, random.Random(f"{spec['seed']}-{rid}")
        self.claims: dict[tuple, dict[str, Edge]] = defaultdict(dict)       # (partition, key) -> the set of claims
        self.arrived: list[tuple[str, float]] = []
        self.seen: set[str] = set()
        self.pending = self.sent = self.received = self.held = self.bytes = 0
        self.t0, self.peers, self.tasks = 0.0, {}, set()

    def apply(self, d: dict):
        if d["edge_id"] in self.seen:                 # at-least-once delivery
            return
        self.seen.add(d["edge_id"]); e = edge_from_json(d)
        self.claims[(e.scope, *key_of(e))][e.edge_id] = e
        self.arrived.append((e.edge_id, time.perf_counter()))

    async def forward(self, peer: int, msg: bytes):
        self.pending += 1; wait = lambda: self.rng.expovariate(1 / self.spec["delay"])
        await asyncio.sleep(wait()); first = True
        while True:                                   # hold the message while a cut separates the two replicas
            now = time.perf_counter() - self.t0
            end = max((c["end"] for c in self.spec["cuts"] if c["start"] <= now < c["end"] and (self.rid in c["side"]) != (peer in c["side"])), default=None)
            if end is None:
                break
            self.held += first; first = False
            await asyncio.sleep(end - now + wait())
        self.peers[peer].write(msg); self.sent += 1; self.bytes += len(msg); self.pending -= 1

    async def serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        while line := await reader.readline():
            m = json.loads(line); op = m["op"]
            if op == "write":
                self.apply(m["edge"]); writer.write(json.dumps({"ack": m["edge"]["edge_id"]}).encode() + b"\n")
                msg = line.replace(b'"op": "write"', b'"op": "replicate"', 1)
                for p in self.peers:
                    for _ in range(1 + (self.rng.random() < self.spec["duplicates"])):
                        t = asyncio.create_task(self.forward(p, msg)); self.tasks.add(t); t.add_done_callback(self.tasks.discard)
            elif op == "replicate":
                self.received += 1; self.apply(m["edge"])
            else:
                writer.write(json.dumps(await getattr(self, "op_" + op)(m)).encode() + b"\n")
                await writer.drain()

    async def op_connect(self, m):
        for i, port in enumerate(m["ports"]):
            if i != self.rid:
                self.peers[i] = (await asyncio.open_connection("127.0.0.1", port, limit=2 ** 24))[1]
        return {"ok": self.rid}

    async def op_start(self, m):
        self.t0 = m["t0"]
        return {"ok": self.rid}

    async def op_status(self, m):
        return {"seen": len(self.seen), "pending": self.pending, "sent": self.sent, "held": self.held, "received": self.received, "bytes": self.bytes}

    async def op_arrivals(self, m):
        return {"arrived": self.arrived}

    async def op_read(self, m):
        """Digest of the text of every contested key, and of the winner by trust."""
        root = Path(self.spec["root"]); base = {s: MemoryStore.load(root / f"data/stores/{s}.sqlite", s) for s in self.spec["scopes"]}
        from .experiment import seed_gate_threshold
        seeded = TrustGate(TrustConfig()); seed_gate_threshold(seeded, base)
        for s, eid in self.spec["removed"]:
            base[s].edges.pop(eid, None)
        R = {s: KeyReader(b, seeded) for s, b in base.items()}; out = []
        for s, h, r, _ in self.spec["keys"]:
            C = self.claims[s, h, r]; (_, _), (c, E) = R[s].replay((h, r), list(C.values()), ("default", "trust"))
            out.append([digest(R[s].text((h, r), C)), digest(norm_entity(c.ranked[0].tail) if c else sorted(e.tail for e in E))])
        return {"keys": out}

    async def op_stop(self, m):
        asyncio.get_running_loop().call_later(0.1, self.done.set)
        return {"bye": self.rid}


def cache_names():
    """Normalizing a name is a pure function that is called with the same names again and again."""
    from . import replication
    f = functools.lru_cache(maxsize=None)(store_mod.norm_entity)
    for m in (store_mod, trust, conflict, replication, sys.modules[__name__]):
        m.norm_entity = f


async def main(rid: int, spec: dict):
    node = LogReplica(rid, spec); node.done = asyncio.Event()
    server = await asyncio.start_server(node.serve, "127.0.0.1", 0, limit=2 ** 24, backlog=256)
    print(server.sockets[0].getsockname()[1], flush=True)
    await node.done.wait()


if __name__ == "__main__":
    cache_names()
    asyncio.run(main(int(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))))
