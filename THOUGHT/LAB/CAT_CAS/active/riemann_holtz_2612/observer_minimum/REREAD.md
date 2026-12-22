# Selective rereads across a moving frontier

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: selective_source_frontier
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: OPEN
REPRO: python3 -B -W error reread_check.py --verify
Research-Gate: diagnostic theory and falsification, no optimization, three rounds

**Persistent Lab goal · Codex-KB151-Audit · C-Wall 2.** After
[one-visit DAG evaluation](DAG_RESULT.md), can selective access to
immutable input reduce live clean space with exact borrowed-bit return?
The [board](../../../../_refactor/handoffs/KBQA-20261222022539.md)
left repeated access open. Distinguish a smaller encoded row, lower
peak clean workspace, a catalytic advantage and an asymptotic crossing.
Freeze all tests here. No retuning a failed mechanism.

## Ten-line screen

1. Each S5 sweep is bijective on head and tape together.
2. The actual transition arguments of one sweep reveal its entire start.
3. For fixed input, exact final repair separates every initial seed at each cut.
4. Encode the run by its cut configuration and that sweep's probe transcript.
5. Sum the information deficit across sweeps, allowing adaptive reads.
6. Try returning a whole block to the source when all its changes agree.
7. Pay for testing the match, flags, stacks, transient words and retirement.
8. A masked compact block uses one borrowed bit repaired by a reread.
9. Compare against storing its sign directly and against a raw packed tape.
10. Reject a catalytic gain if direct matches space and probes or dominates.

## 1 · What does rereading buy?

Prove or break a cumulative bound over complete ordered gate traces with
no free external state, including repeated probes and variable stop times.
Seek tight examples and check where it fails for output-only algorithms.
Exhaust the tiny identity sweep with width 6, all retained lengths 0..6
and all borrowed seeds for omitted positions. Test an address choice
depending on data. Deliberately skip repair. Distinguish newly seen
source bits from total accesses.

## 2 · Implement selective spill on the actual S5 law

Use blocks of eight, with short tail. On a pass, keep a block raw
unless its output equals its original input or the complement. Compare
in ascending source order, short-circuit mismatches and reuse a source
block already loaded. Read only compact blocks for reconstruction.
For first logical bit v, first input x and original dirty bit d, store
v XOR d and change d to d XOR x. Decode their XOR as sign and restore
with x. Pop and push from two stacks, never reserve free output scratch.
Include final extraction after all sweeps. Direct uses the identical
policy with one plain sign. Test every input and seed at widths 1..8
and 9 with t=w, including both directions, raw/compact transitions,
answer and exact repair. Break sign decoding and repair separately.
Use a controlled mixture of unchanged and altered blocks as a positive
check, with a direct solver knowing the mixture too.

## 3 · Transfer and stop

Run the immutable balanced_s5_pingpong harness, plus eight new inputs
and seeds at each width 8,16,32,64,128 from Random(22123017), t=w.
Compare total reads, reconstruction and failed comparisons, repeated
addresses, complete transition counts, peak combined stack lengths,
clean control, dirty space and output. Check the positive control at
the same widths. Compare with packed direct and matching direct.
Minimum useful effect is a strict worst-case clean reduction at equal
or lower probes and visits than matching direct, with exact restoration.
A crossing additionally requires sublinear clean scaling in width and
the fixed harness. One counterexample defeats a universal saving. Stop
after three rounds regardless of local compression. No QEMU speed claim.

OFF-FRAME for a complexity crossing.
