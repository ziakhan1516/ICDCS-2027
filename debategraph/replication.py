"""Replicas of the memory that exchange writes asynchronously (PROTOCOL_REPLICATION.md).

Each replica is a process of its own. It accepts writes over TCP, applies them at once and forwards them
to its peers. Delays, duplicates and a network partition are emulated by the sender. The same messages
feed one store per write policy, so the policies can be compared on identical deliveries.

`derived` recomputes trust and validity marks at read time from the claims that a key holds. The result is a
function of the set of claims, so replicas that hold the same claims return the same text.
"""
from __future__ import annotations

import asyncio
import functools
import hashlib
import json
import random
import sys
import time
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path

from . import conflict, store as store_mod, trust
from .config import ConflictConfig, TrustConfig
from .conflict import find_conflicts
from .contract import Edge, SourceType
from .store import MemoryStore, norm_entity
from .trust import TrustGate

ARRIVAL = {"append": (TrustConfig(), False), "admission": (TrustConfig(supersession=False), True), "supersession": (TrustConfig(admission=False), True)}
digest = lambda x: hashlib.sha256(json.dumps(x).encode()).hexdigest()[:12]
key_of = lambda e: (norm_entity(e.head), norm_entity(e.rel))


def edge_to_json(e: Edge) -> dict:
    return {**asdict(e), "source_type": e.source_type.value, "support_set": list(e.support_set)}


def edge_from_json(d: dict) -> Edge:
    return Edge(**{**d, "source_type": SourceType(d["source_type"]), "support_set": tuple(d["support_set"])})


def fresh_gate(seeded: TrustGate, cfg: TrustConfig) -> TrustGate:
    g = TrustGate(cfg)
    g.committed_scores, g.committed_displacing = list(seeded.committed_scores), list(seeded.committed_displacing)
    return g


def derived(base: MemoryStore, claims: list[Edge], seeded: TrustGate) -> MemoryStore:
    """The store as if the claims of one key had been written in the order of their event times."""
    st, gate = base.clone(), fresh_gate(seeded, TrustConfig(admission=False))
    for e in sorted(claims, key=lambda e: (e.t_valid, e.edge_id)):
        gate.evaluate(st, replace(e, t_invalid=None))
    return st


def read_key(st: MemoryStore, key: tuple[str, str], rank: str = "default"):
    """The conflict set of one key, or None, and the claims stored on it."""
    E = [e for e in st.edges.values() if key_of(e) == key]
    C = find_conflicts(st, E, ConflictConfig(rank_mode=rank)) if E else []
    return (C[0] if C else None), E


class Replica:
    def __init__(self, rid: int, spec: dict):
        self.rid, self.spec, self.rng = rid, spec, random.Random(f"{spec['seed']}-{rid}")
        root = Path(spec["root"])
        self.base = {s: MemoryStore.load(root / f"data/stores/{s}.sqlite", s) for s in spec["scopes"]}
        self.seeded = TrustGate(TrustConfig())
        from .experiment import seed_gate_threshold
        seed_gate_threshold(self.seeded, self.base)
        for s, eid in spec["removed"]:
            self.base[s].edges.pop(eid, None)
        self.stores = {m: {s: b.clone() for s, b in self.base.items()} for m in (*ARRIVAL, "origin")}
        self.gates = {m: fresh_gate(self.seeded, c) for m, (c, _) in ARRIVAL.items()} | {"origin": fresh_gate(self.seeded, TrustConfig())}
        self.seen: dict[str, float] = {}
        self.retired: dict[str, float] = {}          # decisions of other replicas that arrived before their edge
        self.pending, self.sent, self.held, self.received, self.t0 = 0, 0, 0, 0, 0.0
        self.peers: dict[int, asyncio.StreamWriter] = {}
        self.tasks: set[asyncio.Task] = set()

    # -- applying a write --------------------------------------------------
    def apply(self, d: dict, decision: dict | None) -> dict | None:
        e = edge_from_json(d)
        if e.edge_id in self.seen:                   # at-least-once delivery
            return None
        self.seen[e.edge_id] = time.time()
        for m, (_, on) in ARRIVAL.items():
            self.gates[m].evaluate(self.stores[m][e.scope], replace(e), enabled=on)
        st = self.stores["origin"][e.scope]
        if decision is None:                         # this replica accepted the write, so it decides
            before = {x.edge_id: x.t_invalid for x in st.edges.values()}; mine = replace(e)
            r = self.gates["origin"].evaluate(st, mine)
            decision = {"committed": r.committed, "rho": mine.rho_trust, "retired": {i: st.edges[i].t_invalid for i in r.invalidated_edge_ids}}
            assert all(before[i] is None for i in r.invalidated_edge_ids)
        else:
            if decision["committed"]:
                st.add_edge(replace(e, rho_trust=decision["rho"]))
            for i, t in decision["retired"].items():
                self.retired[i] = min(t, self.retired.get(i, t))
        for i in [i for i in self.retired if i in st.edges]:
            t = self.retired[i]; old = st.edges[i].t_invalid
            if old is None or t < old:
                st.edges[i] = replace(st.edges[i], t_invalid=t); st._graph = None
        return decision

    # -- links -------------------------------------------------------------
    async def forward(self, peer: int, msg: bytes):
        self.pending += 1
        await asyncio.sleep(self.rng.expovariate(1 / self.spec["delay"]))
        cut = self.spec.get("cut")
        if cut and (self.rid in cut["side"]) != (peer in cut["side"]):
            now = time.time() - self.t0
            if cut["start"] <= now < cut["end"]:
                self.held += 1
                await asyncio.sleep(cut["end"] - now + self.rng.expovariate(1 / self.spec["delay"]))
        self.peers[peer].write(msg); await self.peers[peer].drain()
        self.sent += 1; self.pending -= 1

    async def serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        while line := await reader.readline():
            m = json.loads(line); op = m["op"]
            if op == "write":                        # from a client
                dec = self.apply(m["edge"], None)
                writer.write(json.dumps({"ack": m["edge"]["edge_id"], "t": time.time()}).encode() + b"\n")
                msg = json.dumps({"op": "replicate", "edge": m["edge"], "decision": dec}).encode() + b"\n"
                for p in self.peers:
                    for _ in range(1 + (self.rng.random() < self.spec["duplicates"])):
                        t = asyncio.create_task(self.forward(p, msg)); self.tasks.add(t); t.add_done_callback(self.tasks.discard)
            elif op == "replicate":                  # from another replica
                self.received += 1; self.apply(m["edge"], m["decision"])
            else:
                writer.write(json.dumps(await getattr(self, "op_" + op)(m)).encode() + b"\n")
            await writer.drain()

    # -- control -----------------------------------------------------------
    async def op_connect(self, m):
        for i, port in enumerate(m["ports"]):
            if i != self.rid:
                self.peers[i] = (await asyncio.open_connection("127.0.0.1", port, limit=2 ** 24))[1]
        self.t0 = m["t0"]
        return {"ok": self.rid}

    async def op_status(self, m):
        return {"seen": len(self.seen), "pending": self.pending, "sent": self.sent, "held": self.held, "received": self.received}

    async def op_claims(self, m):
        return {"ids": sorted(self.seen), "t": time.time()}

    async def op_dump(self, m):
        """What every policy stores and returns for each contested key, once all messages are in."""
        out, ms = [], defaultdict(list)
        for scope, h, r, true in self.spec["keys"]:
            key, row = (h, r), {}
            for name, mode, rank in (("surface", "append", "default"), ("recency", "append", "default"), ("trust", "append", "trust"),
                                     ("admission", "admission", "default"), ("supersession", "supersession", "default"), ("origin", "origin", "default"),
                                     ("derived surface", "derived", "default"), ("derived trust", "derived", "trust")):
                t = time.perf_counter()
                if mode == "derived":
                    claims = [e for e in self.stores["append"][scope].edges.values() if key_of(e) == key and e.edge_id in self.seen]
                    st = derived(self.base[scope], claims, self.seeded)
                else:
                    st = self.stores[mode][scope]
                c, E = read_key(st, key, rank)
                ms[name].append(1000 * (time.perf_counter() - t))
                one = name in ("recency", "trust", "derived trust")
                got = ([c.ranked[0]] if one else c.ranked) if c else E
                full = c.as_prompt() if c and not one else sorted([e.tail, f"{e.rho_trust:.2f}", e.t_invalid is None] for e in got)
                row[name] = {"stored": digest(sorted(e.edge_id for e in E)), "validity": digest(sorted((e.edge_id, e.t_invalid is None) for e in E)),
                             "scores": digest(sorted((e.edge_id, round(e.rho_trust, 9)) for e in E)), "returned": digest(sorted({norm_entity(e.tail) for e in got})),
                             "text": digest(full), "true": any(norm_entity(e.tail) == norm_entity(true) for e in got)}
            out.append(row)
        return {"keys": out, "ms": {k: sorted(v)[len(v) // 2] for k, v in ms.items()}, "seen": self.seen}

    async def op_stop(self, m):
        asyncio.get_running_loop().call_later(0.1, self.done.set)
        return {"bye": self.rid}


async def main(rid: int, spec: dict):
    node = Replica(rid, spec); node.done = asyncio.Event()
    server = await asyncio.start_server(node.serve, "127.0.0.1", 0, limit=2 ** 24)
    print(server.sockets[0].getsockname()[1], flush=True)
    await node.done.wait()


if __name__ == "__main__":
    # Normalizing a name is a pure function, and a long-lived replica normalizes the same names again and again.
    cached = functools.lru_cache(maxsize=None)(store_mod.norm_entity)
    norm_entity = store_mod.norm_entity = trust.norm_entity = conflict.norm_entity = cached
    asyncio.run(main(int(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))))
