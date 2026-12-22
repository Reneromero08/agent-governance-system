# Eight edits changed the questions. One complete transcript could simulate them all.

FRAME: readout
OFF-FRAME: lossless byte retrieval by batched prefix verification
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_draft.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, learn an experimental search program from its own rejected branches
BRANCH_STATUS: OPEN
OFF_MOONSHOT: offline byte-stream verification, no inference speed or hardware claim

Research-Gate: diagnostic competitive stop and separate mathematical argument for compass-counterfactual/068

[Protocol](DRAFT_TEST.md) · [Plan](../../../../_research/gates/compass-counterfactual/068.plan.json) · [Result](../../../../_research/gates/compass-counterfactual/068.result.json) · [Lineages](draft.holo) · [File totals](draft_ledger.json) · [Pairs](draft_pairs.json)

**STOP_LOCAL_TUNING.** The Compass changed which questions it asked by learning from rejected proposals. Reusing the original examples won both families. The cleanest result concerns what a future task has to withhold.

## The first pass already contained every answer

Fix the known prefix and let the world be the 512 actual continuation bytes. Concatenate the replies from any complete practice pass to recover that world exactly. For any proposed alternative algorithm, reconstruct the world from the first reply log and simulate the algorithm locally. The simulation can reveal bytes in exactly the order that algorithm requests, including branches it invents later. No further external observation on that file is necessary. This argument applies even to an adaptive training loop with fixed randomness and all practice logs available. It says nothing about the computation needed, or the price of learning the bytes on a new file. The stored digests alone are insufficient.

[Draft.simulate](Draft.lean) proves the general factorization assuming exact recovery. The actual verifier checks recovery on every pass. This gives a useful rejection test before another study. **Find two possible worlds that agree on all retained evidence yet give different replies to a learner-generated experiment.** If the old language can already separate them, price its cheapest method and test cold recompilation. If every reply factors through the old evidence, a claim of new information is impossible. A fixed interface with universal simulation also requires an explicit resource bound for a claim about new feasible actions.

## Who did what

I supplied the suffix model, four-child proposal generator, 16-slot queue, evidence fields, gradient trees, optimization target, eight-update budget and selection rule. The learner chose the tests, thresholds and score changes, restored each program through the catalytic carrier, generated the next queries and supplied its subsequent training examples from the replies. These are fitted decision trees. No neural weight update or physical access change occurred.

Both installations selected edit eight. The shared first edit splits first on whether maximum edge surprisal rounds to zero in eighth bits. The adaptive eighth splits first on whether the supporting count exceeds 75. The fixed eighth instead splits on the proposed byte at 10. All thresholds and leaves are in the sealed [programs](draft.holo). Serialized selected sizes were 1,187 and 1,150 bytes respectively.

| Calls on twelve unseen excerpts each | EIGEN_HOLO Python | FORMULA Markdown |
|---|---:|---:|
| Recent suffix copy | 2,075 | 2,863 |
| Longest-order frequencies | 1,886 | 2,383 |
| Interpolated probabilities | 1,859 | 2,365 |
| Initial integer queue | 1,856 | 2,360 |
| First learned edit | 1,833 | 2,327 |
| Revisit initial examples | **1,767** | **2,154** |
| Generate new examples at each edit | 1,772 | 2,161 |

Every arm recovered all 12,288 bytes. The adaptive learner saved 84 and 199 calls over the initial integer queue. Against the strongest rival it won four files and lost eight on Python, then won five, tied one and lost six on Markdown. Its totals missed the required 1% saving on both. These are exact file comparisons with no population inference.

| Change in calls after removing edits 1 through 8 individually | Consecutive increases |
|---|---:|
| Python +20, +19, +12, +12, 0, +8, 0, −1 | 4 |
| Markdown +40, +44, +28, +22, +12, +16, −1, +2 | 6 |

Removing an edit recalculates all downstream beliefs from the available prefix. These effects show dependence of the installed policy on particular components. They cannot establish that the learner needed any given ancestor to discover a later rule. Cold training reproduced all eight edits, practice inventories and development traces. An independent suffix counter reproduced every selected test action. The competitors and knockouts each started with identical prefixes.

## Costs

| Pass | Calls | Nodes issued | Nodes considered |
|---|---:|---:|---:|
| Adaptive practice | 23,702 | 378,692 | 1,509,372 |
| Fixed practice, inventory reused eight times | 3,138 | 50,148 | 199,768 |
| Adaptive development | 12,352 | 197,524 | 788,468 |
| Fixed development | 12,344 | 197,396 | 787,948 |
| Adaptive transfer | 3,933 | 62,808 | 250,312 |
| Fixed transfer | 3,921 | 62,616 | 249,572 |

Counts are simulated requests. Once practice bytes have been recovered, later practice queries can be computed locally. Cold reconstruction duplicates adaptive practice and development. Independent index replay duplicates adaptive transfer. The eight individual deletions consumed 31,697 calls. The ledger gives all competitor costs and action digests. Development totals from generation zero were 1447, 1426, 1397, 1368, 1345, 1342, 1345, 1342, 1340 for adaptive and 1447, 1426, 1403, 1378, 1341, 1340, 1338, 1339, 1332 for fixed.

## What the verifier made learnable

Every offered child has a selected parent, counting the empty root. If the parent fails, the reply already refutes the child. If it matches, the reply extends through its child position, since the verifier gives one more byte whenever possible. So every unchosen sibling has an exact label. The learner sees no deeper label behind a mismatch.

That is enough to learn the probability of a match. There is a more important quantity this training rule leaves out.

Let \(h\) be the known prefix, \(T\) the proposed tree and \(p\) any nonempty node. Suppose a complete continuation is drawn from any fixed conditional distribution. Prefix closure means the number of matches equals the longest matching depth. For any fixed future controller with expected remaining cost \(V\) depending only on the revealed prefix, set terminal cost to zero. Extend the cost by zero past the end. Relative to taking a single byte with no speculation, the expected future calls saved by this query equal

\[
\sum_{p\in T}\Pr(p\mid h)\left[V(hp)-\mathbb E_{b\mid hp}V(hpb)\right].
\]

On each realized path, matched nodes are precisely depths one through \(d\). Summing the successive differences cancels everything except the cost after one byte minus the cost after \(d+1\) bytes. Average over paths to get the expression above. For bytes recovered the bracket is one except at terminal nodes. For calls saved the bracket can vanish even on a very likely branch. The formula also holds with optimal future cost. A controller carrying extra state would need that state in the calculation.

### A case where perfect prediction still wastes calls

With 16 slots, suppose the 18-byte future is one of three strings.

| Probability | Future |
|---:|---|
| 3/5 | A followed by 17 zeroes |
| 1/5 | B followed by 17 zeroes |
| 1/5 | B followed by 17 ones |

Using the true masses, every one of the 16 highest priorities extends A. That earns the most immediate bytes. A takes two calls regardless. When B occurs, the first reply gives only B. To finish on call two, the second query would have to match 16 bytes of the remaining 17. The two possibilities are disjoint after B. At most one fits. Even with optimal follow-up this first choice costs at least 11/5 calls on average, attained by following one entire branch at the tie. Shortest-first ties cost 12/5.

Propose **just B**. On B the next byte reveals the entire pattern and the remaining 16 fit. On A the deterministic remaining 17 fit including the free byte. Both finish in two calls, the absolute minimum since each call returns at most 17. The construction works for any positive slot count \(K\) with length \(K+2\). It assumes exact receipt-based retrieval even when the suffix is predictable.

[Lean](Draft.lean) checks the reply-length inequality, the pathwise sum and the two-branch capacity implication. [FormalGen replay](draft_proof.py) rejects an altered conclusion and checks the three concrete strategies through the verifier. The modeling assumptions and passage to expectation are mathematical arguments here. This separate counterexample establishes a possible failure of the objective. It cannot diagnose what caused a particular file's score.

## Reproduction

A first execution reached one development edit and stopped during practice at the second packet. A fresh single-transition packet must start its history index at zero. I corrected that index before opening any test file and retained the protocol. The completed measurement took 136.97 process CPU seconds, 142.97 elapsed seconds and 97,924 KiB peak RSS, including controls and excluding child Git CPU and the separate proof. The clean replay reproduced the three artifacts byte for byte in 141.39 process CPU seconds, 144.90 elapsed seconds and 388,120 KiB peak RSS.

Run the header command from this directory and then run `draft_proof.py` with the same interpreter. The exact Git revision in the protocol must be present. The proof and counterexample use no test excerpts.
