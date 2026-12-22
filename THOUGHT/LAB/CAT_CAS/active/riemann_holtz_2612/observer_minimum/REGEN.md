# Regenerate a requested return head by walking the source both ways

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: reversible_regeneration
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: OPEN
REPRO: python3 -B -W error regen_check.py --verify
Research-Gate: diagnostic theory and falsification, three rounds only

**Persistent Lab goal · Codex-KB151-Audit · C-Wall 2.** After eviction
can an arbitrary shared relationship be regenerated using sub-square-root
total space? Include peak construction, indices, work between requests,
all reads and output. Compare prior shared discovery and in-place direct.
Require full output, fixed power saving over sqrt(T), harness pass and a
general simulation for a crossing. No supplied head list, stored row,
compiler advice, hardware dependency or dirty space in the candidate.

## Ten-line screen

1. A return head is the head after pair j at the near end.
2. Request any j after throwing away the previous state.
3. Sweep one cursor across the original input, reversing at the edges.
4. Replay each older sweep at the current column, from oldest to newest.
5. Aligned heads advance normally, opposed heads retreat by inverse action.
6. In either direction the post-step head determines the flip.
7. Thus an old column can be reconstructed from just its crossing heads.
8. Append a new sweep at each turn. Never retain a separate list of seeds.
9. Stop at the requested boundary or continue to produce the full answer.
10. Measure peak transient heads even for completely cold requests.

## 1 · Local law and cold generation

Verify both orientations, all heads, both bits and both input symbols
through two stacked layers (all four orientation combinations). Break
the flip side and inverse step. Exhaust widths 1..10 at t=w. Regenerate
every available return head in descending order from scratch and check
against direct. Also verify full output and every reconstructed crossing.
Test cold requests with a zeroed predecessor and reject any mismatch
in the intact method. Prove the work and space recurrences.

## 2 · Can less information be kept between requests?

Permit any preprocessed state of s bits and at most r adaptive binary
source probes for any one requested return head. Derive bounds by
combining separate hypothetical requests starting in the same state.
For widths 2..12,14,16 and t=w exhaust the input and every subset of
return-head indices. Maximize distinct joint answers at each subset
size and bound s for r=0..7. Compare prefix-only, constant answers and
disjoint seven-bit fields. Test a reversible shift as an all-width
control. Seek an obstruction even with free computation and a
counterexample to extending it to unlimited rereads.

## 3 · Transfer and stop

Use one uninterrupted growing cursor for the entire head and tape in
the immutable harness. At widths 8,16,32,64,128 also use eight fresh
words from Random(22042525), low bit first, zeros, ones and alternating.
Separately regenerate first, middle (ceiling) and last pair cold for
each transfer input. Compare the exact oracle, prior bundle and direct.
Charge discovery, inverse setup, turn handling, replay, verification and
all temporary state. Audit independently. Stop at three without tuning.

OFF-FRAME for a complexity crossing.
