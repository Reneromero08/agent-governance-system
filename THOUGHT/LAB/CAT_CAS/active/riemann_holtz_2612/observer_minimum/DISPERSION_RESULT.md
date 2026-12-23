# The input can steer a covering walk, but coverage does the work

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: endogenous_point_coverage
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
OFF_MOONSHOT: delayed equality is a diagnostic. Full transfer uses the stock S5 grid.
REPRO: python3 -B -W error dispersion_check.py --verify && python3 -B -W error dispersion_audit.py
Research-Gate: diagnostic theory, one candidate, stopped. Hardware dependency: none.

**Yes for deterministic coverage on every starting tape. No evidence of
a computational advantage from the feedback.** The input determined a
different order of tests without fresh coins or extra borrowed bits.
Every unequal pair separated, and the tape returned exactly even on early
exit. A fixed order met the same sharp worst-case bound. A different
one-pass certificate gives a better worst-case reread guarantee without a tape.

[Plan](DISPERSION.md) · [Construction](../../c_wall_2_multitape/moonshot_core/candidates/cand_s5_dispersion.py)
· [Replay](dispersion_check.py) · [Independent audit](dispersion_audit.py)
· [Receipt](dispersion_receipt.json). Run REPRO here. The AGS graph returned
the [prior card](../../../../_refactor/handoffs/KBQA-20261223203523.md).
Its [one-cut bound](BORROWED_POINT_RESULT.md) already includes a selector
computed from the whole input and the initial tape. Here the computation
can revisit the source after seeing a reply. Each visit is charged.

## 1. Dispersion over steps, with no distribution over tapes

Use the same width w, number of borrowed bits k and prime p as the prior
experiment. Put M = 2^k. Interpret x in n = ceil(w/k) base-M digits,
most significant first. These are coefficients, highest degree first,
of F_x over the field modulo p, with M < p < 2M. Evaluate at points
0 through M-1. On the comparison task, first observe x at the initial
borrowed point d, then admit y. Compare both evaluations. If they match,
extend the visited interval one place left when the common residue is odd
and one place right when even. Stop at a difference or after n tests.

The interval consists of offsets [-L,R] relative to d, modulo M. Before
M visits either adjacent point is unvisited. The dirty register contains
d + offset modulo M. Moving by new offset minus old offset preserves that
invariant. Subtract the last offset at exit to restore d. Only the two
extents and current displacement are needed, not a log of past decisions.
All clean arithmetic and control storage counts. The comparison uses
O(k + log w) total bits including the k dirty bits.

For every x != y, F_x - F_y is nonzero of degree at most n-1. Consequently
**any** t distinct probes contain at most n-1 ties. A full walk has tie
fraction at most (n-1)/M, matching the earlier uniform single-probe bound
as a frequency over time. The first n suffice because n <= M. This holds
even if inputs depend on the starting tape. Generating a sequence this way
does not make its first element random. A deterministic computation on
fixed inputs and fixed tape has one trajectory.

### An exact obstruction to shortening the walk

Fix d. Allow either side to answer each common query with one symbol from
a p-element alphabet. The next query can depend arbitrarily on the joint
transcript. Each response depends only on its respective input and that
transcript. No uncharged side channel from x or y chooses the next point.

On equal inputs the transcript consists of identical reply pairs, so there
are at most p^t equal paths of length at most t (pad after termination).
If two different diagonal inputs shared a path, the mixed pair would follow
it too and be accepted. Hence p^t >= 2^w. Equivalently, if t is too short,
some *unequal* pair is still tied after t probes on that tape. This holds
for adaptive queries. More generally a separate c-bit prefix message from
the first side can increase the count by at most 2^c.

| Width w | k | p | Minimum paired tests in this model | Source reads for full reconstruction |
|---:|---:|---:|---:|---:|
| 8 | 3 | 11 | 3 | 24 |
| 16 | 8 | 257 | 2 | 32 |
| 32 | 10 | 1031 | 4 | 128 |
| 64 | 12 | 4099 | 6 | 384 |
| 128 | 14 | 16411 | 10 | 1,280 |

On these five widths p^(n-1) < 2^w <= p^n by integer arithmetic. Both
walks therefore attain the minimum worst-case test count. This counts
communication through the replies, **not** simultaneous memory. A
controller seeing both raw inputs is outside that model.

## 2. Counterexample and controls

At width 8, x = 8 has digits (0,1,0) and y = 64 has digits (1,0,0).
Their polynomials are z and z squared. They agree only at 0 and 1.
The response at 0 is even, so the next point is 1. At 1 the response
is odd, steering back toward 0 if 1 was the first point. Feedback needs a
third probe from two starting tapes. Forward order needs it from only one.
The independent pair census confirms these are also the two worst counts
over all unequal pairs. The feedback can correlate with the ambiguity.

Eight initial tapes times all 256 x 256 ordered inputs were checked against
equality of actual S5 endpoints, including the head. The full endpoint map
is injective since every local update can be reversed. This explains why
the comparison can skip simulating both endpoints. No full computation
is inferred from that shortcut.

| Control | Observed result |
|---|---:|
| Feedback, correct and exactly restored | 524,288 / 524,288 |
| Fixed order, correct and exactly restored | 524,288 / 524,288 |
| Distinct full orders per starting tape under feedback | 61–64 |
| Paired tests, feedback / fixed | 579,848 / 579,842 |
| Wrong after stopping feedback at two tests | 3,490 |
| Wrong if always probing the original position | 47,974 |
| Restoration failures if the offset is left in place | 50,022 |

The independent audit counts ordered pairs by partitioning inputs into
equal-reply groups. No new parameters were selected. The six-test
aggregate difference is an exact census difference, not a timing claim.

A test reads w bits of x and w of y and takes 2n modular multiply-adds.
After the first x scan, feedback reread 444,480 x bits in aggregate,
fixed order 444,432. Both reread 16 in the worst width-eight case.
This is worse than the previous fallback's five. A deployed comparison
can simply stop at that fallback instead. With no summary at all, direct
comparison after the cut reads at most eight x bits and can stop on the
first difference (1,044,480 late reads across the census). The prior
four-bit prefix cache achieves a much smaller uniform-pair mean.
These methods optimize different costs. No speedup follows from a small
number of field probes.

### A better answer to the late question

Mask both inputs by the repeated k-bit starting word. Count the ones of
the first masked word. The implementation uses the borrowed register as
the low counter initialized at d, a clean carry, and a clean copy of d.
Subtract d from the count and restore the register. Choose the minority
symbol in the first masked word and let its count be m. During a single
pass over the reference, reread the source only at occurrences of that
symbol. Reject a mismatch, an excess occurrence before probing it, or
a shortfall at the end. If accepted, the two minority position sets have
equal size and one includes the other. They must coincide.

This gives at most floor(w/2) late source reads on **every** input and
tape with O(log w) state and one initial scan. The zero mask works with
just an ordinary count. All eight mask histograms agree with the clean
control on all ordered pairs by the bijection induced by masking.
The census observed 751,800 late reads and worst four. The improvement
is a guarantee on worst-case rereads at scale, not the mean on uniform
pairs or an advantage over every finite-width cache.

The prior cut result gives 2^c sum_{j<=r} binom(w,j) >= 2^w for c clean
bits and r worst-case late probes on unequal pairs, even with arbitrary
restored dirty space. For r < w/2 the left tail divided by 2^w is at most
exp(-2(w/2-r)^2/w), by applying the exponential moment bound
cosh(t/2)^w <= exp(w t^2/8) and minimizing over t. Therefore

    w/2 - sqrt(c w ln(2) / 2) <= r <= floor(w/2)

for the optimal r with enough clean bits for the count and indices.
At logarithmic clean space this pins down the leading constant 1/2.
That is a bound on delayed exact equality, not a multitape lower bound.

## 3. Full return to C-Wall 2

The full candidate stores each response in slot offset modulo n. The
visited offsets form n consecutive integers, so these slots never collide.
After restoring the tape, recover the sorted-by-offset nodes from d and L.
Compute divided differences and expand the Newton polynomial in place.
Distinct points guarantee nonzero denominators. The original digits fit
in those same slots. The full forward and reverse S5 sweeps operate on
those digits without a second decoded tape. Output is returned only at
the end. No test oracle is called by the solver.

The cost is n input scans, n^2 modular multiply-adds, n(n-1)/2 modular
divisions and the same number of expansion updates, then w^2 S5 steps.
Prime selection by odd trial division is shared with the prior study
and charged per invocation, with O(2^(3k/2)) trial divisions as a loose
bound. The meter reserves n(k+1) response bits, k dirty bits,
14(k+1) arithmetic bits for values, products and modular inversion,
eight bitlength(w) counters and 16 control bits at t=w. These are logical
workspace budgets, excluding immutable input, sealed output, Python
runtime and external verification. The stock direct meter counts w+7
only. Even removing all scratch leaves n(k+1) >= w.

The unrestricted [core](../../c_wall_2_multitape/moonshot_core/core_wall2_harness.py)
reported PRUNED_NO_SUB_SQRT_SCALING, marginal 1.7188. At width 128 the
response array alone is 150 bits, the candidate charges 454 and direct
charges 135. Direct reads 128 source bits. All 2,048 small full endpoints
and 80 additional seeded checks matched with exact tape restoration.

The input and borrowed state can jointly guarantee coverage. Eliminating
blind spots by making more visits did not eliminate the width of the live
frontier. A different simulator might regenerate responses without keeping
the array, and must then charge all suspended state during recursive use.
No unrestricted lower bound, sub-square-root simulation or C-Wall 2 crossing.
