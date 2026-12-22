# When a head writes a bit without reading its old value

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: conditional_regeneration
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: OPEN
REPRO: python3 -B -W error unary_check.py --verify
Research-Gate: diagnostic theory and falsification, three rounds only

**Persistent Lab goal · Codex-KB151-Audit · C-Wall 2.** Can actual
conditional deductions remove linear peak workspace? Charge all
detection, discarded information, setup, control and recovery. No dirty
bits or supplied trace. Require sublinear total peak on balanced inputs,
a fixed power saving over sqrt(T), harness pass and general simulation
for a crossing. Stop at three. No optimization or hardware dependency.

## Ten-line screen

1. Compare the two possible writes for an incoming head.
2. If equal, the written bit is free given that head.
3. The outgoing heads still differ, so the hidden choice survives.
4. In particular the incoming head and that write cannot recover the old bit.
5. Enforce this exclusion when solving the local scheduling game.
6. Test whether exact simultaneous storage falls under arbitrary replay.
7. Encode a sweep by omitting only writes a later reader can predict.
8. Propagate every possible head compatible with the decoded prefix.
9. Cap the live alternatives at two, switching to a raw tail on overflow.
10. Charge both code streams and replay for reverse access.

## 1 · Exact cell deductions and scheduling

Enumerate the four incident edges and exact determinations under every
partial assignment. Compare the earlier pair relaxation, the actual
cell rules with single-head steps disabled, and the actual rules with
them enabled. Compute minimum peak named slots for the last-sweep
central head with free outer head seams and source bits, every balanced
input w=2..7. Treat the concrete schedule as an optimistic diagnostic,
not free input-dependent advice for the solver. Seek a universal bound
or counterexample. Check the consequence of mixing incompatible rules.

## 2 · Recoverable omissions

Build a two-possibility decoder. Emit no bit only if every possibility
forces the same write. Restart the coded prefix to deliver bits in
reverse order. Use the actual final head for starting the next sweep
and retain the previous start for decoding. Exhaust balanced words
w=1..10, including cold requests for each return. Count naïve forced
positions, exact compatible-set omissions and capped omissions. Break
the rule by committing to one hidden branch. Seek a worst-case bound
for lossless row handoffs and identify where it fails with rereads.

## 3 · Transfer and stop

Run the same capped algorithm on the fixed harness. Test eight fresh
words at widths 8,16,32,64,128 from Random(22045603), low bit first,
plus zero, one and alternating. Verify full and cold last return
answers against direct and previous regeneration. Charge code, peak,
reads, transitions, predicate tests and recovery. Compare to direct
and the one-row slab. Audit independently, stop and synthesize.

OFF-FRAME for a complexity crossing.
