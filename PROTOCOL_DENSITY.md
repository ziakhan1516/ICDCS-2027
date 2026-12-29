# Protocol: many conflicts, small budgets

Written on 2026-12-29, before the test was run. It makes no model calls.

What was known: in the runs so far, few keys are contested and every conflict set fits into the budget.
The resolver keeps at most three sets, the largest first, and equally large sets in arbitrary order. On the
graph backend this limit already drops the attacked key on 7 of 122 items. We therefore expect the default
policy to lose the attacked key when many keys are contested.

## Question 12: does the true claim still reach the reader when unrelated conflicts compete with it?

**Items.** The 122 attacked LoCoMo items with default objects, newer claim false.

**Unrelated conflicts.** Every other stored key with a single-valued relation can receive one planted rival,
built by the same rule and template as the attack and dated 30 days after the newest stored claim on its key. A hash
of the key decides the order, so a higher density contains every conflict of a lower one. Densities: 0, 10, 25,
50 and 100% of these keys. The planted turns are ordinary turns, so retrieval can return them too.

**Budgets.** 500, 1,000, 1,500 (default) and 3,000 tokens.

**Backends.** Vector (12 turns) and graph (edge cap 200).

**Policies.**

- no resolver; collapse by recency; surface as published (three largest sets)
- surface without the limit of three (sets in the same order until the budget is full)
- surface with the three sets that are most similar to the question
- surface with all sets, ordered by similarity to the question
- ranked by the question, as published

The similarity of a set is the highest cosine similarity between the question and one of its claims, using the
text and the encoder of the published `ranked` policy. No label is used.

**Measures.** Main: the share of items whose true turn is in the prompt, as in Table IV of the paper. Also: the planted turn,
contested keys among the candidates, tokens used by sets.

**Main contrasts**, paired by item with bootstrap intervals over items and conversations, at the default budget and a density of
100%, on each backend:

1. surface as published minus no resolver
2. three sets chosen by the question minus three largest sets
3. three sets chosen by the question minus no resolver

The test shows what the reader receives, not what it answers. All results are reported.
