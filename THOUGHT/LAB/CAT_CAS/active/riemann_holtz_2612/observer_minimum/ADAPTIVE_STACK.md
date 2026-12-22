# Can nested adaptive reuse remove the clean recursion stack?

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: nested_predicate_reuse
CORE_TARGET: tall_skinny_treeeval
BRANCH_STATUS: OPEN
REPRO: python3 -B stack_check.py --verify
Research-Gate: diagnostic theory and falsification only, three rounds, no tuning

**Persistent goal · C-Wall 3 targeting C-Wall 2 · Codex-KB151-Audit.**
Test an adaptive call schedule on arbitrary nonlinear binary nodes.
Every initial borrowed bit must return exactly. Success requires the
effective control stack to disappear without a substitute frontier,
address, read-only schedule, external clock or unpaid replay of comparable
size. For the Wall 2 transfer require o(H) clean bits at fixed word width
on genuinely growing depth, no exponential unwind, and account for dirty
space. Even that would still need a general simulation theorem.
No optimization, hardware claim or return to the closed geometry lane.

## Ten-line mathematical screen

1. A live call must XOR a predicate of a subtree value into target t.
2. Write its value as f(L,R) and let i range over all b-bit words.
3. Let a = [L=i] and c = predicate(f(i,R)).
4. Pick one borrowed bit s distinct from t. Its initial value is unknown.
5. If s is set, call the left subtree to toggle t by a.
6. Call the right subtree to toggle s by c, then repeat step 5.
7. Repeat the right call to restore s. Net toggle of t is a AND c.
8. A child may borrow its parent's pending target provided it returns it.
9. Row and phase can still be a clean stack. Count compulsory right calls.
10. If these force a linear control floor, prune regardless of the wrapped score.

## Frozen rounds and falsifiers

1. **Adaptive reuse.** Compare the actual before/after branch schedule
   with always taking both left calls, and separately omit restoration.
   Exhaust all one-bit gates and all inputs at height one, every width-3
   input pair for the fixed nonlinear node, every dirty seed and both
   target polarities. Check both exact equality and SHA-256 at return.
   Require actual changes of schedule and counterexamples for both nulls.
2. **Nested reuse.** Execute unwrapped trees with only two arbitrary
   borrowed bits shared across the entire computation. All four dirty
   seeds. Exhaust all binary leaf vectors for heights 1 to 3 on the
   harness law. Use one independent leaf vector per (b,H) for b=2,3
   and H=1,2,3, plus a held-out b=2,H=4 case. Seed 220136, in that order.
   Compare a direct recursive oracle and a packed iterative traversal.
   Check unfinished ancestor reuse, exact output and actual restoration.
   Count leaf probes, predicate evaluations, transfers and control fields.
   Prove the worst-case cost, including any implicit continuations.
3. **Transfer or stop.** Test whether adaptive row order, dirty seeds
   or clean replay can remove the control cost. Derive a lower bound
   for the schedule, keeping its mandatory calls, and check against
   counted traces. Use the immutable tall-skinny oracle unchanged, with
   two-level blocks for its eight-lane wrapped DAG and a direct layer
   control. Charge both frontiers, all variables and an explicit frame
   budget. Quantify the full unwrapped frontier separately. A wrapped
   success alone fails. No tuning or successor run.

Strongest alternatives include direct phase-free recomputation where
affordable, direct depth-first evaluation and direct rolling layers with
the same access rights. A surviving root alone cannot certify a catalyst.
The [prior board case](../../../../_refactor/handoffs/WALL3-20261222005600.md)
shrunk node storage. This test reuses a still-live ancestor's scratch
across calls. The [search ledger](../../c_wall_2_multitape/moonshot_core/TREE_LEDGER.md)
already rules out ordinary exponential unwinding. The point here is
whether dirty-dependent omission of recursive calls escapes that test.
Stop after the evidence and board reply. OFF-FRAME for a complexity crossing.
