# Can the Compass learn what its own measurements cost?

FRAME: readout
OFF-FRAME: scalar cost returned on ordered binary trees
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_selvedge.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, discovering which substitutions preserve experimental cost
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim

Research-Gate: diagnostic preregistration for compass-counterfactual/049

[Plan](../../../../_research/gates/compass-counterfactual/049.plan.json) · [Wicker](wicker.md) · [Dialect](dialect.md)

## What the learner gets

A scalar meter on ordered full binary trees with leaves 0 or 1 and
an upper bound K on hidden states. Both the leaves and a join have a
state and an integer toll. Joining adds both child costs and a toll
depending only on the two child states, and returns a deterministic
parent state. No machine name, candidate rules, state meanings, prices,
target examples or supplied tests. Cold start per meter. Use K only for
certification and stopping. One fixed algorithm across families.

* Bisect uses Wicker's pooled binary error localization on one row per
  leaf. The tree defines the split points. Pay one count on the root
  then one left count at each unresolved internal interval. K = 3.
  Balanced deployments must match the actual Wicker counter.
* Span M uses the number of transfers to write the ones in leaf order.
  Each contiguous run takes ceiling(length/M) records, with M in 2,3,4.
  K = M squared plus M, for prefix and suffix residues or a solid run
  with one residue. This is a software model of restricted writes.

These physical models and the exact bounds are human choices. No claims
about learning arbitrary black boxes. The new test concerns what can be
deduced by building experiments from failures under these assumptions.

## Discovery and proof

A probe wraps a fragment in a one-hole tree and subtracts the fragment's
standalone reading. Equal states must agree on all these differences.
Start with no tests, a leaf representative and the two literals plus all
ordered pairs of known representatives as the boundary. Discover a new
representative on a new signature. Otherwise challenge a proposed merger
by composing an existing test (including identity) with one more join
on either side. Try representative siblings first, then boundary siblings.
On a discrepancy retain the new test and repeat. Deterministic short
first ordering with left hole first. The live learner uses a branching
classifier so only tests relevant to a current ambiguity need be bought.
Keep old readings across all splits. Stop at K distinguishable states
and a classified boundary, or stop as incomplete on exhaustion.

Require explicit evidence distinguishing every pair of K representatives,
and each boundary tree from every other possible destination than its
assigned representative. Standalone readings then give its toll by
subtraction. Induction certifies the result for all finite inputs,
conditional on the bound. Verify independently by reachable joint states
and local tolls. A one-state restriction keeping the entire memo must
fail a witnessed contextual equality. Compute the exact number of
successive context depths needed for full separation by allowing every
sibling and both orientations at each step, starting from a single class.
Record experiment ancestry separately. Recover each program from the
complete reversed memo with zero calls. No chronology claim from a
successful recompilation. A learned experiment is a new derived test.
Every raw finite tree was legal at the start.

## Price and transfer

One paired census. Compare blind full signature columns under the same
closure procedure and direct verification. The latter knows the law for
design only. Build representatives by shortest closure, obtain test
contexts by refining all true states with all one-step extensions until
separated, greedily covering unresolved pairs. Use the same certificate
criterion, reducing tests per boundary tree to rule out other states
greedily. Meter every fact used in the resulting proof. Also report
unverified white-box calculation. If source is trusted the acquisition
cost is zero and there can be no economic case for rediscovering it.
With an unknown implementation, bare transition readings alone cannot
tell whether any transition secretly changes the state. More than K²+2
readings can be spent on checking this. A one-call saving is logically
possible. No claim of an optimal proof.

Freeze all calibration transcripts, experiments, transition costs and
choices in .holo before independent grading. Use the Wicker archive
7039288d22042130e047cc0b97758f0de807e2e1 with the exact same path sorting
and sampling convention, indices 16 through 23 on each of ink and source,
outside the prior panel. For each block take the first 32 sampled 16-bit
words, least significant bit first. Per four bits independently choose
identity or first difference (XOR with the preceding original bit, reset
to zero). Every encoding pays 128 fixed selector bits separately. Optimize
over all 2^128 choices on a balanced tree using dynamic programming,
breaking ties by lexicographically smallest selector string. Inspect
the chosen encoding once per block, including that call in the price.
Require exact decoding, price and global optimum on all 16. Compare with
raw, minimum ones and a trusted exact calculation. Report program sizes,
probe leaves, wall and CPU time, memory and verification separately.
No throughput claims. No generalization from correlated blocks.

No variants, calibration retries or tuning. Cap per arm and meter at
100000 calls, 5000000 leaf inputs, 16 deployments. Abort on an invalid
certificate or exceeded cap. Score once for all meters. Stop local tuning
on any failed comparison. Keep the moonshot active and check after scoring.
