# Whole sweeps without trajectory storage

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: relative_sweep_return
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: OPEN
REPRO: python3 -B -W error sweep_check.py --verify
Research-Gate: diagnostic theory and falsification, three rounds only

**Persistent Lab goal · Codex-KB151-Audit · C-Wall 2.** The
[local jumps](DEMAND_RESULT.md) still visited every sweep. Try a
return of the tape with a *different* head. Verify the entire final
state and exact restoration. Separate actual sweep omission, savings
after verification, and any advantage over direct. No stored trajectory,
lookup of past rows, compiled endpoint map or supplied period.

## Ten-line screen

1. Head updates multiply on the right. Left relabeling commutes with them.
2. The two nonlinear predicates can break that symmetry.
3. Keep two fixed sets of visited post-update heads, without their order.
4. After j trips let the tape return to source with head g.
5. A translated copy works if the predicates agree on left translates by g.
6. Verify further powers against the same sets until failure or closure.
7. Apply the accepted powers to the head and skip the corresponding trips.
8. Track parity of all tape changes on one borrowed bit to filter checks.
9. Count a clean reference to its seed and repair even on a failed search.
10. Direct can track parity cleanly or check only for exact head returns.

## 1 · Does the law allow head drift?

Enumerate universal commuting head relabelings that preserve the input
bits. Then derive the weaker path condition. For a single round trip,
fold the left and reverse sweeps with target (g,x) for each of 120 heads.
Count exactly how many words through width 128 admit at least one more
copy and how many admit unlimited copies. Check graph closure and
productive cycles for the unlimited case. Bound by 120·120² states
per mode. Exhaustively check the counts to width 10. Test necessity
of the predicate check by removing it. Supply no census to the solver.

## 2 · Adaptive online test

On the actual S5 law, run complete round trips on a single live row.
At a parity match, compare the row exactly with the immutable source,
using the seed as scan orientation. Certify copies of any observed
prefix as above. Take the first successful skip with as many certified
copies as fit, then finish the remainder normally. Restore the dirty
bit by source and live parity even if nothing skipped. Count masks,
indices, filtering, scans, predicate checks, residual work and repair.
Exhaust t=w for widths 1..14 with both seeds. Also test omission of
repair, using parity as equality, and skipping without checking drift.
Positive controls are the two known four-sweep witnesses with balanced
time, and zero nonlinear predicates with the original group law.
Distinguish omitted sweeps from fewer paid evaluations. A witness from
the earlier study is a control only.

## 3 · Transfer and stop

Run the untouched balanced_s5_pingpong harness. Use eight fresh words
each at widths 8,16,32,64,128 from Random(22132817) plus zero, one
and alternating inputs, t=w. Test both seeds. Compare ordinary direct,
matched clean, exact-cycle-only direct and the prior local-jump method.
Count whole sweeps, group products and predicate accesses, reads, state
and any setup. Require at least one genuinely omitted sweep pair with
lower product and predicate counts after certification on fresh inputs
for transfer evidence. A catalytic win additionally needs a clean
saving without higher work against matched direct and a crossing needs
sublinear clean scaling and a harness pass. Stop at 3/3, no tuning.

OFF-FRAME for a complexity crossing.
