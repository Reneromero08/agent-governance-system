# Study 265. What can the Compass prove from eight to 102 visits?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh replay265.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error

[Previous study](STUDY264.md) / [Plan](PLAN265.md) /
[Analytic assumptions](BASIS264.md) / [Formal receipts](../precision_limits265/)

## What did the Compass learn?

**Eight visits are necessary and 102 suffice** for the specified
worst-case diameter of a complex midpoint. The previous bounds
were six and 103. The minimum remains unknown.

The strongest counterexample for one schedule was a poor
teaching example. It agreed with the same log readings at
only eight times. Asking for a much smaller displacement,
just large enough to fail the task, yielded a pair agreeing
at 10,221 times. This one pair challenges every schedule
inside those times. The Compass learned to ask for a new
such pair precisely where its current proof ran out.

On the constructive side it removed time index 92 and added
a projection at **5 pi / 256**. This uses the same measured
values again. A compact description of the projection
coefficients then cut the number of uses needed to justify
the extra setup from 62 to three, compared with the prior
103-site schedule under the same coding rule.

![Proof of eight and extra complex direction](VISITS265.png)

### What is being guaranteed?

Use the known double zero at $s_0=0.75+10i$ in the finite
order-64, radius-68 Primon control. Vary the same 139 real
outer prime coordinates in their normalized box. The target
is the mean of the two zeros in the radius-0.2 disk about
$s_0$, counted with multiplicity. For **every compatible
transcript**, any two such means must be at most **62.025793
millionths apart** in the complex plane. The unknown log gain
is constant within one column. Each visit gives one bounded
log magnitude at $7+0.87ij$, $0\le j<10240$. The cap is
$9.5\,10^{-6}/2^{27}$ per measurement including rounding.
The schedule assumes random access. Its last index is 9442.

The 76 numerical Picard levels and .03 per-weight tolerance
remain frozen. The waves here are analytic controls in the
finite family. No new spectral band, astronomical observation
or independent population enters. Individual root labels,
unrestricted gains that vary between sites, prime identification,
the infinite Euler product and physical existence all require
separate arguments. A necessary count for *diameter* also
does not imply that count for *point error* at the same
numerical threshold. Two possible points more than one
tolerance apart could still share an acceptable estimate.

## Why seven visits can fail, even for an adaptive reader

Run a deterministic reader on the rounded log column of the
unperturbed wave, with gain one. A pair of valid waves with
sufficiently distant midpoints yields a set $R$ of exceptional
times. Everywhere outside $R$ the same integer really is
admissible for both. Thus the path on this common column must
hit $R$. Otherwise the same choices and replies remain
possible on both waves. Inside $R$ we give the reader every
benefit of the doubt. A hit is necessary, and may still be
insufficient. Repetition cannot help with this obstruction.

For the numerical premise see [the analytic bound](BASIS264.md)
and [the integer check](wall264.py). Round the real tangent
matrix to denominator $10^8$ and **define** the opposing
vectors and gain shifts by their integer numerators. Outside
$R$ the normalized absolute linear response is at most .99999
on that grid. The guard includes the error on all 139 matrix
entries, the nonlinear complex log remainder and half a tick
of the common column. Signed integer arithmetic cannot overflow
on the enforced box. Each pair must pass both an order-ten
residue test and a direct enclosure of both roots on each side.

### From a few pairs to a proof

A leaf forces one hit in its set. For an internal node choose
a required set $R$ and children that each force at least $d$
visits. The support of a child is the union of every set it
uses. If $R$ has empty intersection with the intersection
of the child supports, then **every hit in $R$ is absent
from some child's support**. That child still needs $d$
other visits. This proves $d+1$ without requiring disjoint
supports. The argument orders proof steps, independent of
the order in which the reader pays.

In the diagram, node 84755 uses sets 484, 286 and 98.
Their sizes are 20, 23 and 26. Every two overlap but no
time belongs to all three, forcing two visits. At the
root of the full proof, set 151 requires a hit among
**1, 3, 12, 13, 14, 15, 16, 17**. Each of the eight choices
leaves a verified seven-visit demand outside itself.

The [standalone checker](bare265.py) takes just the referenced
vectors and proof indices from the search, recalculates
all 10,240 tangent rows, and verifies the 541 used pairs
without reading any saved masks or successful grades.
It recomputes the 182,756 steps with complements of supports.
The minimum direct lower bound over those pairs is
**62.093889 millionths**, safely above 62.025793. The full
eight-visit proof omits 103 of the 644 sets in that bank.

### Which predictions survived?

| Registered test | Observed result |
| --- | --- |
| [Compact opposition](PLAN265.md) | The six-site attack went from 10,232 possible exceptions to 19. The earlier infinity-norm proposal gave 5,101. Disjoint depth rose from three to five. Price sorting also gave five and failed to improve it. |
| [Fractional packing](PACK265.md) | The bank started with 263 distinct sets. Feedback admitted 300 more and uniform protection admitted one. Fractional values rose from 5 to about 5.465386 and 5.048918. The predicted seven did not follow. |
| [Whole visits](WHOLE265.md) and [support proof](CORE265.md) | Both controls admitted six hits. The 563 active sets required seven, using only 362 sets in a separate proof. The proposed seven-hit list still failed when challenged. The new opposing pair needed just 34 possible exceptions versus 10,225 for the large displacement. |
| [Online requests](LIVE265.md) | Fourteen new pairs passed. The first proof search exhausted 240,000 states. It did not decide eight. |
| [Intersect the last sets](MEET265.md) | An empty intersection resolves the final two-hit demand. A surviving site requests a new pair protecting it. This yielded the eight-hit proof with 67 more pairs, 54,778 internal visits and 906,052 terminal checks. The nine-hit attempt exhausted 192 further requests. All 259 additions passed both checks. |

The fractional argument charges a nonnegative integer $y_r$
per required set. If one visit carries at most $L$ credit,
$n$ visits require $nL\ge\sum_r y_r$. For the active bank
the measured fraction is $546538654/100000003$. An explicit
site allocation bounds the fractional optimum above by
$546538658/99999999$. No tighter solution of this LP on
that bank could prove seven. Whole visits matter.

The uniform control draws the same sizes of protected lists.
Both use the **active arm's** current prices for admission.
This isolates how times are picked under a common test.
It does not compare two fully adaptive learners. The 174 initial
solves produced 114 accepted candidates, 32 with no candidate,
ten stalls and 18 unstable. There were 111 distinct proposed
vectors. The 48 packing rounds used 384 attempts per arm,
748 proposals and 20 stalls overall. All 301 admitted pairs
passed. Fifty pricing problems used 263 restricted LP iterations.
The two later proof searches tried six directions for each
of 14, 67 and 192 requests. This is offline computation and
uses no new measured columns.

## How a complex direction paid for itself

The [transfer test](MAP265.md) refuted the idea that sites
useful for hitting known counterexamples necessarily give a
good measurement schedule. The 94 sites with positive cover
prices alone gave a sufficient upper bound of 72.539930
millionths. That is **inconclusive** for actual recoverability.
They overlapped 21 of the original 103 sites. Adding all
73 remaining sites and pruning gave 107 visits, compared
with 103 for a uniform expansion and 103 for the unchanged
path. There were 481 LP fits and 149 price rows reused.

[One-at-a-time tests](SWAP265.md) then tried every addition,
scoring each by its effect on the limiting projection before
repricing the top four. They repriced each possible deletion
along each selected path. Both additions helped at 104.
With all additional directional checks, **all three paths**
reached 102. There were 1,450 new fits and 510 reuses. The
guided addition did not uniquely explain the gain.

The winning design simply dropped index 92 from the
103-site incumbent. Every price row sums exactly to zero,
eliminating the unknown constant gain. A price bounds the
projection of the first-order complex displacement, charging
the full remaining coordinate error. The first six rows
gave a diameter bound of **62.028160** millionths. The
outermost corner suggested a further strip at 5 pi / 256
(3.515625 degrees from real). Its intersection with the old
strips, including 3 pi / 256, cut the bound to **62.019928**,
including the [higher-order estimate](BASIS264.md). This
also explains why a scan with only one extra line at a time
could miss the result. The chosen 101-site path ended at
62.073276. That failure of a sufficient test leaves other
101-site schedules and proofs open.

### Independent delivery test

[The protocol](DELIVERY265.md) was fixed after schedule
selection. The reader sees signed log ticks and the public
model. It centers the integers, finds a surrogate in the
relaxed set, checks it with intervals and returns its
order-ten complex midpoint. The bound on any accepted answer
is **62.019930 millionths**, with two output ticks allowed.
The numerical routine can abstain on a failed fit. The
diameter proof holds independently of that fit.

[All three responses](direct265.json) passed with no
abstentions. Direct root enclosures gave errors at most
10.258815, 10.258815 and 15.222027 millionths.
The first two are one control under two different gains.
The code, proposal and error report agreed bit for bit.
There were **two** independently seeded perturbations.
All 306 readings were charged and checked against the actual
analytic wave. Each column used 2,754 precision steps at
depth 27 per visit. The three columns used 19,278 sensor bits
and 243 reply bits before padding, plus the shared setup.

## Can we afford the proof?

![Bits paid once and bits paid per column](COST265.png)

The [registered compression test](BASIS265.md) uses a
different representation of a price vector. If $k$ time
prices are nonzero, zero total weight gives one equation.
The encoder proposes $k-1$ nearly vanishing residuals from
the 139 prime directions. It sends the ranks of the two
index subsets. The [receiver](codec265.py) solves the square
system in ball arithmetic, rounds and recenters to exact
integers, then charges every residual on all coordinates.
The reconstructed coefficients need not be identical to
the original coefficients. The bounds have to survive.

All 13 systems, dimensions 92 through 96, produced exactly
the earlier integer strip bounds without a literal fallback.
Each compressed row uses one flag, seven size bits, and
$\lceil\log_2 {n\choose k}\rceil+\lceil\log_2 {139\choose k-1}\rceil$
rank bits. Send 9 bits for the sample count, 14 for each
index, 4 for the number of extra angles and 8 per angle.
The 102-time proof shrank from 27,294 to 1,185 raw bits.
The decoder repeated all six earlier replies exactly on
the same tapes. This is a compatibility test on known
answers. No new observations were acquired for compression.

| Byte-aligned bits | 103 visits | 102 visits |
| --- | ---: | ---: |
| Setup with original price vectors | 24,808 | 28,736 |
| Setup with equation indices | 2,496 | 2,632 |
| Each column, including answer | 6,584 | 6,520 |
| First exchange with equation indices | 9,080 | 9,152 |
| Three exchanges with equation indices | 22,248 | 22,192 |

At $m$ columns the new comparison saves $64m-136$ bits.
That is a loss of eight at two, a gain of 56 at three.
The older comparison saved $64m-3928$ bits. The comparison
assumes the same public model, shared reader and reusable
schedule with separately padded fields. Seven matrix solves
at setup replace communication. Neither format is known to
minimize bits. The eight mandatory visits cost at least 504
sensor bits under this fixed 63-bit code. This gives no
universal message lower bound for other encodings.

## Reproduce the results

From this directory use a managed disk-backed TMPDIR with
Python 3.14.4, python-flint 0.9.0, NumPy 2.3.5, SciPy 1.16.3,
Matplotlib 3.11.2, the Lab FormalGen installation and Lean
4.35.0. The launcher limits threads, CPU affinity and priority.

~~~bash
set -e
bash ../compass_cpu.sh replay265.py --check
bash ../compass_cpu.sh basis265.py --check
bash ../compass_cpu.sh decode265.py --check
~~~

The replay rebuilds the common path, tests the sealed pairs,
verifies both support calculations, grades delivery and
runs the strict paired audit and plots. For just the
independent lower bound run double261.py and bare265.py
with the same launcher and --check. To repeat the slower
searches use `bash ../compass_cpu.sh search265.py --check`.
The sealed proof does not depend on an LP solver returning
an optimal solution. The [Lean file](CompassMask.lean)
proves the support rule, size and code consequences, and
the separate fractional bound. The [FormalGen chain](verify265.py)
checks conditional demand and charge at three inputs.
Specific memberships, error enclosures, root locations
and logarithm estimates are numerical or analytic arguments
outside the Lean kernel. The compact wire test is separate
from those two receipts.

[Seven independent OpenCode Go reviews](delegate265.json)
contributed the opposition, fractional, set and time
designs and the adversarial checks. Local tests decided
which suggestions survived. Corrections during integration
included an output field name collision in the packing
report and a stale proof module reference in the dependency
check. Both were fixed before their respective receipts.

| Local checkpoint | Commits |
| --- | --- |
| Initial plan, opposition and grade | 96f9384e5, 6de1c0811, bec0294a6 |
| Fractional and integer tests | cd7c145b8, 1d6cf83a1, 154ac242c, 06e106835 |
| Seven-hit proof and challenge | cd4691474, f385bfa87, d20ede966 |
| State limit and intersection repair | beb93e4dc, 6f5532cb3, a8b65dea5, 28ee8d50c |
| Independent support checks | 29f9d7ef6, f8e759541 |
| Transfer, individual moves and delivery | 722dab3eb, 4974ed7f6, 5cad0d454, 35fb968e5, a3c56b248, 7054d5015 |
| Lean and linked receipts | b3d258d2b, 31812e279, df5a0f878 |
| Compact encoder, decoder and figures | ee4d1bce8, a8d4ad7fe, 62e4a001f, 6763081a5, 6496aa76c |

## Next question

Which proof obligations recur across schedules? The failed
nine-hit search still leaves a verified bank of 836 sets.
Reuse it as a starting point. A short list hitting all of
them is itself a target for a new adversary. For a stronger
lower bound, look for a proof that rules out groups of
whole schedules with a shared analytic inequality, instead
of spending one new pair per surviving list. For a cheaper
design, use the effect of deleting a time on the **whole**
complex polygon. Treat the exact count, unrestricted model
and total cost as open.

carrier: catalytic_tape
geometry: relative orientation across Gaussian split primes
tape-native loop: borrow the centered log packet, shift gain, project, undo and verify restoration
repro: bash ../compass_cpu.sh replay265.py --check
hardware dependency: none
