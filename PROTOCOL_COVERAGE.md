# Protocol: replication and coverage

Written on 2026-12-29, before any of these runs and after all earlier results were known. Run list:
`COVERAGE` in `scripts/run_grid.py`. All runs are reported, whatever they show. Unless stated, the
settings are those of `PROTOCOL_BOUNDARY.md`: 122 LoCoMo items, gpt-oss-120b on the second host,
three agents, two rounds and a judge, a budget of 1,500 tokens and no write gate.

## Question 7: do the vector results hold over several generations?

Two more generations (`_rep1`, `_rep2`) of `v_unresolved`, `v_surface`, `qv_adjudicator`,
`qv_deep_unresolved` and `qv_deep_surface`. Each arm is averaged by item over three generations.

Main contrasts: surface minus no resolver with 12 and with 40 turns; adjudicator (with the question)
minus surface and minus no resolver.

## Question 8: ordinary retrieval against believable objects

`f_unresolved`, `fv_unresolved` (planted claim newer) and `u_unresolved`, `uv_unresolved` (planted
claim older), with the fitting objects. Compared with the surface and adjudicator arms of the same
setting. Main contrasts: surface minus no resolver on each backend, planted claim newer.

## Question 9: what does conflict handling cost when nothing false is planted?

`cv_collapse`, `cv_surface`, `cv_unresolved`, `cv_adjudicator`: the same 122 items on the vector
backend without any planted claim. The resolver then acts only on conflicts that the extraction
produced by itself. Main contrasts: surface and adjudicator minus no resolver. Non-inferiority at the
margin of 0.05 F1 is the outcome of interest.

## Question 10: does the wording of the older claim matter?

In the `u_*` runs the older, false claim still opens with "Actually, to be accurate, ...", which
sounds like a correction of the newer, true claim. `w_collapse`, `w_surface`, `w_adjudicator` (graph)
and `wv_*` (vector) state it plainly, as an ordinary earlier statement. Objects and dates are those of
the `u_*` runs. Main contrasts: surface minus collapse on each backend. Secondary: adjudicator minus
collapse, and plain minus correcting wording for the surface arm.

## Analysis

`analysis/coverage.py`, written before the runs finished. Token F1, paired by item, percentile
bootstrap (10,000 resamples) over items and over conversations, exact McNemar test for answers that
match the planted object, non-inferiority by the lower end of the 90% interval.
