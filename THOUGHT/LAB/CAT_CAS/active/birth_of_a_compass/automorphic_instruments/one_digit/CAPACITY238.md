# How many bits preserve every future contradiction?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify238.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose a third prime probe before seeing its reply
BRANCH_STATUS: OPEN
OFF_MOONSHOT: forecast frame and association recovery on Gaussian prime contrasts
OFF-FRAME: tests a supplied instrument and supplied angular readings

**497 bits exactly** for the fixed-length question in
[the earlier memory experiment](MEMORY237.md). The old bounds
were 490 and 499. The difference between them came largely from
counting the two measured projections in separate rectangles.
Both projections must come from one bounded pair of prime contrasts.

![A coupled row and the two counts inside one bit](CAPACITY238.png)

## The task

There are three fixed rows. In each row, the two contrasts $x,y$
are arbitrary real numbers in $[-4,4]$. They stand for the two
conjugate weight differences at $2+i$ and $3+2i$.
Use $T=10^{12}$ ticks per unit. With $p=864501850484$ and
$q=27463985491171$ the true values in ticks are

$$U=Ty-px,\qquad V=Ty+qx.$$

A visit to one probe returns all three readings in any order.
Each reading can be any integer within the inclusive absolute
tolerance of the corresponding true value. The tolerances are
$E_U=116315810514$ and $E_V=207527058732$. These are settings
1 and 7 of the [existing angular menu](bound236.json). This is the
free scalar model. The actual gas has further structure.

Store a fixed-length message after at least two visits per probe.
The decoder, probe schedule and temporary work space are shared or
uncharged. There is no side information about the underlying rows.
The observer must preserve whether **every** possible future sequence
of reports is feasible. The lower bound needs just one later visit.
The upper bound even preserves the whole feasible set. No requirement
to recover a particular ordering of past messages is imposed.

By sorting at each visit, a feasible assignment exists exactly when
all three ranks fit their intervals. Crossing pairs can be uncrossed
without increasing the largest absolute error. At one rank, let $a$
be the smallest report over visits and $b$ the largest. For the
appropriate tolerance $E$, the true sorted value $t$ must obey

$$b-E\le t\le a+E,\qquad 0\le b-a\le 2E.$$

Within each probe, $a$ and $b$ are nondecreasing in rank. The two
rank orders can differ. A candidate joint catalogue still has to tie
the two lists together.

## Use the inverse projection

Eliminating the two hidden coordinates gives an exact parallelogram

$$|V-U|\le 4(p+q),\qquad |qU+pV|\le 4T(p+q).$$

For the two probes the minima lie in $[-M_j,M_j]$ where
$M_U=4(T+p)+E_U$ and $M_V=4(T+q)+E_V$.
Partition each range into 256 consecutive cells starting at $-M_j$,
padding the last at the upper end. Each cell contains $W_j$ integers.

| Quantity | Probe 1 | Probe 7 |
|---|---:|---:|
| $M$ | 7,574,323,212,450 | 114,063,469,023,416 |
| $W=\lceil(2M+1)/256\rceil$ | 59,174,400,098 | 891,120,851,746 |
| $2E+1$ | 232,631,621,029 | 415,054,117,465 |
| Minimum cell separation for the inner count | 5 | 2 |

For one pair of cells enlarge each by its tolerance on both sides.
Every possible true pair lies inside the enlarged box.
Mark the pair **inner** if every corner satisfies both inequalities.
Mark it **outer** unless one inequality alone excludes the whole
box. The outer test is necessary and may include impossible cases.
Only the inner test is used for the lower bound. Inner cells have
no padding beyond the allowed range because the entire enlargement
lies inside the true domain.

For fixed cell indices there are at most

$$B=[W_U W_V(2E_U+1)(2E_V+1)]^3$$

records. Each rank contributes an offset within its cell and a
width $b-a$. The lower construction uses every such choice.

## Why 496 bits fail

Select three inner cell pairs in increasing first-axis order and
decreasing second-axis order. Require an index separation of at least
5 on the first axis and 2 on the second. Then $(s-1)W+1\ge 2E$ for
the respective separation $s$. At each probe all choices of the
minima and widths leave the two endpoint lists sorted. The two lists
can themselves be the first and second visits.

Every combination of true values from the resulting rank windows
lies in the parallelograms when the two probes are matched in reverse
order. In particular $t=a+E$ and $t=b-E$ are possible simultaneously
at all ranks. The greatest possible next sorted list is $a+2E$.
The least is $b-2E$. Both reports are attainable by applying the
endpoint errors. Two different records therefore have different
sets of possible next answers. Choose a coordinate where the largest
possible answers differ, or, if necessary, where the smallest differ.
One of the two extreme lists is accepted by just one history.

The [count](capacity238.py) extends a chain of cells one row at a
time by taking a two-dimensional prefix sum over eligible predecessors.
[An independent count](audit238.py) fixes the middle row and multiplies
the eligible choices on either side. They agree on
$L=1,981,941,195,566$ triples of cells. Hence there are at least $LB$
distinguishable histories. Their base-two logarithm is about 496.3546.

## Why 497 bits suffice

Every feasible history gives two sorted triples of minimum-cell
indices. Some bijection of the ranks pairs them through outer cells.
Count all such pairs of triples, including repeated indices.
Allow every offset and width, even if some would break sorted order.
Reserve one extra message for histories that fail the range, width
or matching test. Other inconsistent histories can be retained as
exact endpoint records and rejected by the joint solver.

Fix the first sorted triple. Let $A,B',C$ be the sets of second-axis
cells allowed by its three entries. For the second triple we need
multisets of size three with some matching into these sets. To count
them, take the union of the six permuted boxes $A\times B'\times C$.
Averaging the numbers of ordered triples fixed by each permutation
counts each orbit once by [Burnside's lemma](https://math.vanderbilt.edu/rolenl/BurnsideWksheetF19.pdf#page=1).
This accounts for repeated indices. Simply dividing the number of
ordered triples by six would undercount.

The direct computation uses inclusion-exclusion for the identity,
one transposition and one three-cycle, with multiplicities 1, 3, 2.
The audit rebuilds all intersections for every permutation, evaluates
them using interval endpoints and sums over the 2,829,056 possible
first triples. Bit sets and the independent interval implementation
give $H=3,058,972,222,842$ pairs of sorted triples. Thus

$$2^{496}< LB \le H B+1 \le 2^{497}.$$

The upper count has base-two logarithm about 496.9807. Both bounds
use exact integer comparisons. Rounding an estimated entropy to a
nearby integer would not establish the result.

## What was implemented and checked

[Codec](codec238.py) ranks the admissible pairs of triples in
lexicographic order. It then appends offsets and widths in mixed
radix. On decode the first two cell indices use a prefix table, the
third uses the multiset counts, and the second-axis triple uses
restricted counts and the remaining compatible cell set.
Each new pair of visits can be processed by unpacking, updating
rank extrema and repacking. The receiver must keep doing the joint
feasibility check. The compressed record is not a probability model.

The [round trip](audit238.json) matched both original endpoint lists
after every one of 13,184 paired updates on 412 streams from 237.
The [tests](test_238.py) enumerate small alphabets, compare bit counts,
exercise ties and check both ends of the full index range in the audit.
[Lean](ThirdProbe.lean) verifies the interval, cell separation and
projection identities, corner monotonicity and final power-of-two
comparisons at the supplied counts. The grid enumeration, combinatorial
argument and software implementation remain outside the kernel.
[Full replay and third-probe experiments](PREDICT238.md).

This is a message length. It excludes initial partial observations,
the decoder and its work space. It gives no lower bound of 497 bits
for a single sign, for the six Picard levels or for actual quantum
gravity.

carrier: catalytic_tape
geometry: feasible catalogues of three rows with two split-prime coordinates
tape-native loop: restore signed observations from the frozen records and compare digests
repro: bash ../compass_cpu.sh verify238.py --check
hardware dependency: none
