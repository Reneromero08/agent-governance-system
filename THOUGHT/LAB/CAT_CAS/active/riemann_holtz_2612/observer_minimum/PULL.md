# Evolve the question, one coordinate at a time

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: recursive_observables
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: OPEN
REPRO: python3 -B -W error pull_check.py --verify
Research-Gate: diagnostic theory and falsification, three rounds only

**Persistent Lab goal · Codex-KB151-Audit · C-Wall 2.** Replace a history
by recursively transforming the requested observation. Accept arbitrary
read-only input and allow rereads. Require the exact final head and all
output bits, emitted once, without rereading output. Count ALL live space
including dirty bits. A crossing needs O(T^(1/2−epsilon)) for fixed
epsilon > 0, a harness pass and a general simulation argument. Spending
time is allowed. A shorter local description alone earns no transfer.

## Ten-line screen

1. After a cell with bit b the new head is p a_b.
2. A predicate f(p h) pulls back to f(p a_b h).
3. The label h fits in seven bits for any number of known generators.
4. A written bit asks for its old value XOR a predicate on the new head.
5. That predicate can use the same representation.
6. Unknown generators require earlier bit questions.
7. Query the preceding row recursively, with no stored rows or advice.
8. Fold the running predicate back through earlier heads in a loop.
9. Check whether the number of outstanding bit queries or work defeats space.
10. Contrast a paid live-row checkpoint and ordinary in-place evolution.

## 1 · Algebra and its scope

Check both predicates and seven head bits over all group elements,
suffix labels and generators. Break composition order deliberately.
Enumerate the full input cube at w=4,6,8,10,12,14,16. For every depth
1..w and every individual tape and head bit, measure exact GF(2) matrix
rank and distinct rows across the equal contiguous input cut. Compare
identity and half-equality, including a rereading evaluator. The census
is offline only. Do not infer a general space bound from high rank.

## 2 · Literal recursion

Execute the no-row pullback for t=w on every word at w=1..6. Count
source probes, group products, predicate evaluations, live registers,
stack, setup and output. Check every answer against forward simulation.
Test reversed composition and omission of the old bit. Derive exact
work counts by recurrence and audit independently. Look for a uniform
configuration-count obstruction even if the stack is recoded.

## 3 · Transfer and stop

Use the recurrence to cost literal recursion at each fixed harness width.
For tractable full-output checks also run a uniform one-row checkpoint
through t−1, pulling back each last-sweep question separately. Label it
as a hybrid throughout. Test the immutable harness, eight fresh words
per width from Random(22135944), low bit first, and zeros, ones and
alternating at 8,16,32,64,128. Compare raw in-place and shared forward
evaluation. No precompiled answers, extra dirty storage or tuning.
Seek a counterexample to transferring the obstruction to general
observables. Stop at three and report even a failed transfer.

OFF-FRAME for a complexity crossing.
