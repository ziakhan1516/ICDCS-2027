# Protocol: more replicas, more load, larger memories

Written on 2026-12-29, before the test was run. It makes no model calls. Everything runs on one computer
(16 hardware threads, 64 GB), so the processes share its processors. Delays are emulated, as before.

A replica here keeps every claim and derives trust and validity marks at read time. This is the mode that
Proposition 1 of the paper covers.

## Question 13: how do agreement and cost change with scale?

**A. Replicas.** 5, 10, 20 and 40 replicas. The workload of the first replication test: 106 keys, 424 writes in 30 s,
mean message delay 50 ms, 5% duplicates. Two fifths of the replicas are cut off from the others between
seconds 10 and 20. Three trials each. In addition, 20 replicas with three cuts of 4 s, each along a different
line, three trials.

Measures: keys on which all replicas return the same text (derived marks); keys on which all replicas return the same
winner by trust (derived marks, and marks computed on arrival); time until a write is acknowledged and until
every replica has it; messages and bytes per write; keys on which replicas differ just before the cut heals.
Marks computed on arrival are replayed afterwards from the logged arrival order of each replica, with the code
of the first test, so that they do not slow the replicas down.

**B. Load.** 5, 10, 20 and 40 replicas, 50, 200 and 800 writes per second in total for 10 s, mean delay 1 ms, no cut.
The writes are distinct claims on the same 106 keys. Measures: time to acknowledgement and to every replica.

**C. Read cost.** Time to derive the marks of one key, for 2 to 64 claims on the key and for memories of about 1,000
to 64,000 edges. The first test cloned the partition and rebuilt its graph for every claim. The new
implementation adds the claims of the key to the shared graph and takes them out again. It is used only if it
returns exactly the same text as the first one on all 106 keys. Because the text is a function of the set of claims, it can be cached
under that set; the time of a cached read is reported as well.

All results are reported.

## Added after the runs

Two checks were not planned. They use the logs and the stores only, and `analysis/scale.txt` marks them.

* *All replicas agree* becomes rarer with more replicas even if each pair agrees as often as before. We therefore also
  report the mean agreement over pairs of replicas.
* A writer that chooses its event times can also date a false claim before the true one. We count how often the
  trust ranking, with marks derived at read time, still picks the true claim.
