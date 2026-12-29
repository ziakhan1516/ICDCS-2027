# Protocol: replicated copies of the memory

Written on 2026-12-29, before the test was run. It makes no model calls. The replay in
`analysis/order.py` was known: it delivers four claims in all 24 orders within one process. This test
asks what happens on real replicas.

## Question 11: which read policies return the same answer from every replica?

Five replica processes on one machine, connected by TCP. Each holds all ten LoCoMo partitions. The
writes are the true claim and its three planted rivals for every key of the multi-version benchmark
(first item per key, 106 keys, 424 writes). The true claim is first removed from the stored corpus, so
that all four are ordinary writes. Each write goes to a random replica, which applies it, acknowledges
it and sends it to the other four. The writes on a key are issued in the order of their event times,
100 ms apart, and the keys start at random times within 30 s.

Faults are emulated in the sending replica. Every message waits for an exponentially distributed delay,
so messages can overtake each other, and 5% of them are sent twice.

- `local`: mean delay 1 ms.
- `wide`: mean delay 50 ms.
- `partition`: mean delay 50 ms, and replicas 0 and 1 cannot reach replicas 2, 3 and 4 between seconds
  10 and 20. Messages that cross the cut are held until it heals.

Five trials per setting. A trial fixes the replica and the time of each write and the delays.

Policies, all fed by the same messages:

- keep every claim, read by surface, by recency-first and by trust-first collapse. Trust is scored on
  arrival.
- admission gate on arrival; supersession on arrival. Both read by surface.
- both decisions taken once, by the replica that accepts the write, and sent along with it.
- keep every claim and derive trust and validity marks at read time, by replaying the stored claims of
  the key in the order of their event times. Read by surface and by trust-first collapse.

## Measures

After every message has been delivered, for each policy and averaged over the trials: the number of keys
on which all five replicas agree on the stored claims, on the validity marks, on the claims that a read
returns and on the full text of the read; the share of replicas that return the true claim; and the
number of keys whose returned claims differ between trials. Before the cut heals: the share of written
keys on which the replicas hold different claims. Also the time from a write to its arrival at every
replica, and the time of one read with stored and with derived metadata.

That a store which keeps every claim converges follows from its being a grow-only set. The test checks
the implementation, measures how often decisions on arrival diverge under these faults, and tests
whether derived metadata removes the divergence. All results are reported.
