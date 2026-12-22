# Can temporary storage disappear through local regeneration?

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: local_replay_width
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: OPEN
REPRO: python3 -B -W error pebble_check.py --verify
Research-Gate: diagnostic theory and falsification, three rounds only

**Persistent Lab goal · Codex-KB151-Audit · C-Wall 2.** Test sublinear
peak total space at w=t including scratch, suspended work, restarts and
control. Require a fixed power saving over sqrt(T), the unchanged harness
and a general transfer for a crossing. No extra dirty bits, external
advice or hardware. Stop at three. Compare in-place direct and the
previous bidirectional cursor.

## Ten-line screen

1. Limit a local workspace to ceil(sqrt(number of pairs)) pairs.
2. Each slab regenerates its predecessor stream for each local pass.
3. A slab discovers return heads and emits its final head before its row.
4. Test whether suspended consumers can actually relinquish their state.
5. Trade suspension for an explicitly paid boundary row.
6. Ask if any local order can escape the live-value cost.
7. Permit arbitrary deletions, recomputation and receding head moves.
8. Also permit two adjacent heads to replace the input bit.
9. Trace dependencies of a demanded interior head backwards to a boundary.
10. Check whether the required rows or columns force a large live set.

## 1 · Can the order itself remove the peak?

Enumerate exact single-cell consequences of the four incident values
for both directions. Relax to one horizontal plus one vertical value
or two horizontals revealing the whole cell. Allow arbitrary erasure,
overwriting, rereads and recomputation. Seek a lower bound for exact
local-value schedules, even with free outer head seams and initial bits.
Check a central head in the last sweep by exhaustive small games at
widths 2..5 with t=w. Also try deleting the horizontal or vertical
requirement. Specify why this can or cannot extend to coded states.

## 2 · Sublinear active slabs

Use the shared-product relation inside each slab. Partition floor(t/2)
pairs from the start into blocks of ceil(sqrt(floor(t/2))) pairs,
minimum one. Execute on-demand recursion without any row. Count the
peak across *all* suspended generators. Also materialize one reusable
row between slabs, overwriting it only on the final local pass.
Exhaust every balanced input through width 10. Check exact cold head
requests as well as full outputs. Omit a boundary dependency and test
for failure. Derive work and stack recurrences.

## 3 · Transfer and stop

Run the uniform paid-row version on the immutable balanced S5 harness
and eight fresh words at each harness width using Random(22043625),
low bit first, plus zeros, ones and alternating. Also run the recursive
version on these cases through 32. For larger widths use exact recurrence
projections for that version only. Include cold last-head queries. Verify
the full direct and prior cursor answers. Charge reads, products, flips,
setup, checks and output. Seek a counterexample to any generalization
of the local theorem. Stop after these three rounds without tuning.

OFF-FRAME for a complexity crossing.
