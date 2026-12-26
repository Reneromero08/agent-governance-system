# Experiment 32 · Before we open the diary

Research-Gate: diagnostic registration of qch-recovery/002.

[Goal](GOAL.md) · [Board](../../../_refactor/handoffs/KBQA-20261226082924.md) · [Gate](../../../_research/gates/qch-recovery/002.plan.json)

## Questions that can fail separately

1. Is the original receiver even capable of recovery? Extract Part 4 from
   [the original source](../../../CAT_CAS/4_holographic/32_traversable_wormhole/2_wormhole_infinity.py).
   Compute the four matrix units exactly for Bob's Q2 and Q3, losing Q0 and Q1.
   Compare full reversal, a pre-loss repair (H on Q0, controlled X from Q0
   to Q3, followed only at Bob by controlled X then controlled Z from Q2 to
   Q3), omission of its coupling and direct transfer. Test reuse of the
   entangled resource separately from diary recovery. Prove any minimum
   only for a fixed boundary and allowed operations. No circuit search.
2. Does knowledge of how a general code distributes information suffice
   to compile a working survivor operation? Measure the whole channel,
   trace, off-support handling, individual messages and optimality gaps.
3. Does that compilation save useful work against ordinary recovery?
   Only the paired gate can support continuing local optimization.
   High fidelity alone and avoiding a dense matrix alone cannot.

## One draw, no sweep

After committing the plan, passing the gate and committing the source, draw one
256-bit root. Seal it and the code hashes before scoring. Distinct streams
for eight new cases in each of four panels with 4, 8, 64 and 512 emissions.
No seed selection. Synthetic fixtures may check conventions, no graded pilot.
A replay repeats the same draw and preserves the timing record.

The sender has a diary and one half of a Bell pair. Bob has the other half.
At each step a fresh public complex Haar isometry (8 by 4, Gaussian QR
with phase correction) maps the two interior qubits to two interior qubits
and a new emitted qubit. Only Bob's half and the emissions survive.
This tests a new sequential code with constant interior size. It does
not describe a spatial spacetime, a fixed-energy evaporation process or
the original four-qubit circuit. Count the fresh inputs explicitly.

## Access and checks

Compile only from public gates. The delivered program is a list of fixed
linear maps on Bob's registers. No branch can read the message, a label,
the reference, a pre-loss snapshot or a lost register. A rejected support
projection contributes the maximally mixed qubit with its actual probability,
retaining the corresponding reference marginal. No postselection.

For 4 and 8 emissions explicitly trace out the interior and apply the
maps to the reduced survivor density matrices for two secret Haar inputs
and the four matrix units of the entangled-state test. Send those blocks
through the same linear receiver without input labels. The verifier alone
assembles the normalized two-qubit Choi state. Cross-check by streaming.
For 64 and 512 the verifier contracts disjoint source and receiver
operations in causal order with an untouched reference. Each emitted wire
is acted upon only after it leaves, so these operations commute with
later emissions and the final trace. No full long density matrix claim.
Test both secret messages also by separate evolution. Include a wrong-code
receiver on the true signal and a rotation of the inaccessible final
interior. Record individual shifts, including failures.

Independently propagate the complementary channel by tracing radiation
as it is emitted. Compare the executed Bell overlap to a recovery computed
on a square root of that small Gram matrix. Include the fixed marginal
fidelity used in [Wave 5](../../wave5/qcat_v5_hyperbolic_holo_stack_suite.py)
and a feasible dual upper estimate for arbitrary receivers. Do not assume
that the product with the actual marginal is optimal. Report cases with
Bell overlap above 1/2 and at least 0.99, without interpreting either as
exact. Check trace, positivity, factor orthogonality, no unexpected rejection
on true inputs and message/channel agreement to 2e-7. A dual gap is
uncertainty about the optimum, separate from numerical consistency.

## Comparators and cost

Fold the public code from early radiation to late radiation using thin QR.
Retain at most eight support coordinates. At the terminal step alternate
polar maximization and environment update, starting from the identity
environment amplitude, at most 128 updates, stopping at norm change below
1e-12. No fitted parameters. Compare ordinary sequential Schmidt SVD
with the same terminal rule, the same SVD with one polar step, and a dense
direct map on the two small panels with the full terminal rule. Give
each method the same inputs. A rival qualifies if correct and at least
as good in Bell fidelity to 2e-7 on **every** code. Report any loss
to a better receiver. Direct transmission without a scrambler is the
unconstrained sanity baseline, outside the fixed-code timing comparison.

Per service count fresh process overhead, setup and generation, compilation,
program bytes, application to one Bell test and two messages per code,
validation and return. Use single-thread BLAS. Three process-cold repetitions
in rotated order per arm. Time independent grading, controls, stream cross-checks,
source audit and replay separately. Report wall, CPU, RSS, transmitted and lost
registers, clean and borrowed space, discard branches and operation sizes.
Distinguish a software contraction from a physical gate count. Count public
code data even if a seed suffices to reproduce them. No hidden free catalyst.

The [gate](../../../_research/gates/qch-recovery/002.plan.json) requires
ten percent less full service time on every panel beyond the timing
reserve, a wrong-code drop of at least 0.05 and a harmless hidden rotation
within 2e-7. Do not pool. All panels are one paired trial. Record failures,
stop after the single draw and do not retune.
