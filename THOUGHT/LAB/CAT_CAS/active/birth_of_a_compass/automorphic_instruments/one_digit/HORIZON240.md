# When choosing a different probe changes the price of a message

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify240.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict hidden link failures from a separate wave representation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: forecast ambiguity in shuffled split-prime measurements
OFF-FRAME: tests a supplied instrument and supplied angular readings

**A perfect score hid a communication failure.** The frozen four-by-six
code worked on all 4,960 triples from 16 higher Picard candidates.
When we combined older and newer waves it still read every actual
message correctly. Ten of those 31,744 histories admit other replies
that the same code cannot resolve. For the original probe pair, six
symbols from each recorder are necessary. Changing the probes at the
same measurement count reduces the minimum from **36 to 12** message
pairs on those mixed histories.

![Separate recorder costs and parity failures](HORIZON240.png)

## What is measured?

Each numerical wave gives two conjugate versions. The two coordinates
are differences of prime weights at the factors of 5 ($2+i$ and
$2-i$) and 13 ($3+2i$ and $3-2i$). Alice keeps x and y together.
Bob loses the pairing when the lists are independently shuffled.
An angular pair gives a further noisy reading of $y+c x$ per row.
The probe IDs label instruments. The task is to put
three x readings back with the right three y readings. The model is
motivated by the Gaussian Hecke construction in [De Clerck, Hartnoll
and Yang, section 5](https://arxiv.org/pdf/2507.08788#page=21).
The [gas calculation](gas240.py) uses angular log magnitudes at
real part 6, with a numerical sum to radius 68. It tests information
in a model of near-singularity waves. It makes no inference about an
observed black hole.

The decoder has the shuffled observations and the [10 ppm scalar
bounds](SUPPORT236.md). Every assignment must fit one common pair
of coordinates per row, including Alice's pairing and a common
relative sign. The rank recorders know their own permutations to
the mixed lists. Their messages are fixed functions of just those
permutations. They cannot interact, see the numerical lists, or choose
the code after identifying a triple. The decoder can use the lists
as side information. A joint recorder could instead send the link,
one of six permutations.

We report the product of local alphabet sizes. Bit costs and distinct
observed transcripts are separate quantities. A **guarantee** means that on
the given numerical lists, every possible message selects at most
one link. An **actual success** means the reply sent by the source
selects its true link uniquely. A tie is withheld. We count a history
once even if many messages would tie. Neither score implies a guarantee
over every possible set of numerical lists.

## What was known before each test?

1. Commit `77f8d78d3` froze [the population and protocol](HORIZON_PLAN240.md)
   after locating candidate spectral positions. It kept the four-symbol
   code from [239](TRANSFER239.md), nominated 7 and 6 from the error
   widths, and set the target of 80% safety before reading the gas.
2. Commit `2e2395339` sealed the [cosine reference](companion240.json),
   [forecasts](forecast240.json) and [anchor comparison](ANCHOR_PLAN240.md)
   before generating the new angular data. Neon's anchor suggestion
   arrived during the cosine computation.
3. Commit `9dc9989ba` sealed [the first results](match240.json)
   and the [mixed extension](MIX_PLAN240.md) before generating 7
   and 6 on the earlier levels. That extension already knew the
   original mixed failures and the new-only results. Moving the old
   three-symbol table to the other recorder and the adaptive replay
   below were both retrospective.

The [scan](levels240.py) found 16 higher numerical G candidates from
37.661139153 to 41.972774098. Refining the scan step to .005 exposed
two additional candidates in the overlap from 36 to 37. We kept the
overlap out of the new sample. The original 128-bit radial evaluation
failed the 1e-8 check on two high trial points. The [receipt](levels240.json)
keeps both failures. We used 22 interpolation nodes, 224 and 256 bits
for the radial functions, and cutoff/grid pairs 23/56 and 26/62.
The largest recorded check on the new candidates was 1.721 times
10^-12. The fitted systems still use floating point.

The [cosine calculation](companion240.py) used the common spectral
positions and a separate solver at cutoff 25, grid 26, 224 bits.
Its enclosures require a normalized companion within 1e-7 and the
coefficient and Hecke assumptions in [239](TRANSFER239.md). Every
reference rectangle passed the independent [containment check](inspect240.py)
including stress. No reference coefficient enters the decoder.
This is a numerical candidate set. Neither existence nor completeness
has been proved. The 32 new conjugate lifts supply 4,960 triples.
Taking some of the earlier 32 and some of the new 32 supplies
31,744 mixed triples. These histories overlap heavily.

## What the probes change

For a pilot, let $a$ map sorted x to sorted pilot positions and
$b$ map sorted y to those positions. The desired link is
$b^{-1}a$. The y recorder sends $b$ for the first probe. The x
recorder sends either the parity of $a$, the pilot position of
the lowest x, or the entry at $a$ in a fixed table. The four-symbol
table is $(0,1,2,3,3,0)$ in lexicographic permutation order.
Every guaranteed count below includes all feasible rival messages.

| Pool | Probes | Actual ties with full y alone | Parity guaranteed | Four symbols guaranteed | Minimum x by y |
|---|---|---:|---:|---:|---:|
| New, 4,960 | 0 and 5 | 240 | 4,958 | 4,960 | 4 by 6 |
| New | 7 | 120 | 4,960 | 4,960 | 2 by 6 |
| New | 7 and 6 | 120 | 4,960 | 4,960 | 2 by 6 |
| Mixed, 31,744 | 0 and 5 | 1,126 | 31,728 | 31,734 | 6 by 6 |
| Mixed | 7 | 686 | 31,742 | 31,744 | 3 by 6 |
| Mixed | 7 and 6 | 564 | 31,744 | 31,744 | 2 by 6 |

The [new scan](match240.json) also repeated the 9.49 ppm stress on
the new rows. The six entries for guarantees of parity and the
four-symbol code on new rows were unchanged. All relative signs were
resolved and the true assignments survived. The [mixed extension](extend240.json)
preserved the original observations and added only the two new
angular pairs to the earlier 32 lifts. The actual parity ties in
the three mixed arms were 12, 0 and 0. Full y still helps substantially
despite failing as a universal code. On mixed 0 and 5 it resolved
30,618 actual links versus 26,524 without any rank message.

### Why six symbols on both sides?

Hold the opposite input fixed. Two distinct links that fit the same
numerical history now force different messages on the varying side.
Collect such edges across histories. The [cliques](cost240.json)
give separate lower bounds even for encoders that use both local
permutations. Checking a pair of colorings requires a further step.
The [joint replay](cost240.py) compared all competing links, including
those where both inputs change. It attained both bounds on every
panel. For mixed 7, the three-symbol table $(0,1,2,1,2,0)$ from 238
worked when moved to x. The anchor with the same alphabet size failed.

For mixed 0 and 5 the [integer witnesses](witness240.json) use the
same order for both pilots, restricting each encoder to six inputs
$(a,a)$ or $(b,b)$. Five histories (3558, 4983, 23862, 24711, 28763)
force all 15 pairs of x inputs apart. History 208 alone forces all
15 y pairs apart. [Lean](BothSides.lean) checks 24 explicit assignments
against the supplied boxes and strips and derives injectivity of both
encoders on these inputs. They are possible scalar interpretations of
measured histories. We have no evidence that every rival is another
automorphic wave. Sending both complete first permutations attains
the bound.

## Can the Compass ask for the second probe only when needed?

![The three possible assignments on mixed triple 29685](CHOICE240.png)

The [retrospective policy](select240.py) sees the shuffled lists
including 7, before either message arrives. For each possible pair
of parity and y permutation it lists the compatible links. If any
pair admits more than one link, buy probe 6 and try again. Keep the
messages defined by 7 throughout. Withhold if ambiguity remains.

[Replaying from the masked data](select240.json) required no second
probe in the 4,960 new triples, including the separate stress replay.
Only mixed triples **29685 and 30276** triggered a purchase. These
are conjugates of the same triple. At 29685 the y permutation is the
identity. In one-based notation the even reply gives 312. The odd
reply could give 132 or 321. Probe 6 eliminates 132. The actual
reply was even on both triples, which explains why evaluating only
actual answers made the second measurement look unnecessary.

This cost 31,746 mixed probe lists versus 63,488 for always using
both, covering all possible messages on the resulting lists. Counts
exclude the common base readings. Each extra list uses a pair of
angular readings per row. This assumes the option to buy another
probe after seeing the first lists. It ignores control and latency
costs. All probes had already been synthesized. This tests the replay
policy and does not establish a two-purchase bound on unseen data.

## A threshold before the gas is sampled

Suppose every mixed list remains linked to y. Treat the y reading
as a probe with slope zero. Write $E_j$ for the scalar half-width
at slope $c_j$, and $h$ for Bob's x half-width. Here $h=.01415$
and the tightest y reading has half-width .063. Define

$$
 R=\min_{c_j\ne c_k}\frac{E_j+E_k}{|c_j-c_k|},
 \qquad D=2(h+R).
$$

If a y packet keeps its readings in an alternative world, its
coordinate changes satisfy $|\Delta y+c_j\Delta x|\le 2E_j$.
Subtracting the two changes and using the triangle inequality gives
$|\Delta x|\le 2R$. Sharing an x report with a different partner
allows a further $2h$. Thus any rival requires two original x
coordinates at distance at most $D$. This bound uses no Alice data.
It scores probe pairs by a slope difference relative to the errors.

| Linked probes | D | Guaranteed safe | Explicit possible ties | Unclassified |
|---|---:|---:|---:|---:|
| 0 and 5 | .649958902355 | 1,892 | 0 | 3,068 |
| 7 | .048000495314 | 4,720 | 240 | 0 |
| 7 and 6 | .044672710671 | 4,720 | 240 | 0 |

Here "possible" means an adversary can choose readings under the
independent scalar bounds. A zero in the first row means no witnesses
were supplied there. We did not assume a converse for 0 and 5.
The [forecast](forecast240.py) checked all 28 pairs of probes.
The unique smallest radius used slopes about +27.46 and -17.67.
For each of the last two arms there were eight disjoint close pairs,
each in 30 triples. No interval straddled the threshold. All 4,720
safe triples remained unique given the actual full y message. Of
the other 240, just 120 were ambiguous on that message. The smaller
diameter did not change the new-only count.

### When the bound is sharp

Take a pair of active slopes $c,d$ attaining $R$ and set
$v=-R(cE_d+dE_c)/(E_c+E_d)$. For the two sharper designs the
[rational checks](verify240.json) give $|v+c_j R|\le E_j$ for
every linked reading, $R\le .01555$ and $|v|\le .094$. The last
two numbers are Alice's allowances. Take two x values $a,b$ with
$|b-a|\le D$ and let $t=(b-a)/D$. Change the first latent point
by $(2tR,2tv)$ and the other by its negative. Exchange just the
x reports and keep Alice with the y packets. Every pair of clean
reports now differs by at most twice its allowed error, so midpoints
work in both worlds. This construction needs room to stay in the
latent square and independent continuous scalar errors. At a boundary
it need not give distinct quantized ranks.

For the flagged pairs the [integer reports](forecast240.json)
actually give distinct columns using residues modulo 32. The checker
tests the alternative and every corner of the cosine intervals for
the original points. It can leave each other row unchanged. This
shows sharpness for these boxes under free scalar errors. Joint
angular error correlations or additional arithmetic restrictions
can exclude alternative states.

## When do pair warnings suffice?

With the y associations fixed and without Alice, intersect each
y packet's box with its linked strips and project onto x. This gives
an interval. In order of the measured x centers, both endpoints of
the x boxes are nondecreasing. So the columns one packet can use
form a contiguous interval. Put the true matching on the diagonal
by ordering the packets accordingly.

**For any finite number of packets with this interval property,
an alternative matching exists exactly when a pair can exchange.**
For a nonidentity permutation $f$, take the first $j$ with
$f(j)<j$, then the last moved $i$ in $[f(j),j)$. Such an $i$
exists because $f(j)$ must itself move. Then $f(i)>i$ and
$f(i)\ge j$, since otherwise $f(i)$ would be a later moved point
in that same interval. Contiguity gives both cross entries. Conversely
those entries give a swap. [Lean](LinkWindow.lean) proves the
crossing and interval implication. Alice introduces a further
matching constraint. The [239 control](limits239.json) shows why
the converse test can then miss a collective exchange.

In the [independent enumeration](inspect240.json) and [mixed
extension](extend240.json), all five nonidentity permutations were
tested against the actual full y record, with both signs and all
Alice matches. Every actual ambiguity also had a local swap witness
on these data. No case needed an isolated three-cycle to explain it.

A different question holds only the first y permutation fixed and
compares *all* rival links. In nominal 0 and 5 there were 542 swap
comparisons and 8 three-cycle comparisons on new histories, then
2,678 and 62 on mixed histories. Parity separates all swaps and
misses all three-cycles. The lowest-x anchor separates every
three-cycle, but 265 and 1,283 swap comparisons fixed it. The anchor
guaranteed just 4,811 new and 30,977 mixed histories. It is a
three-valued position. It does not define a group homomorphism to
$\mathbb{Z}_3$. One history can contain several of these comparisons.

## Neon's hexagon

![Exact window for a three-cycle to escape every pair check](HEXAGON240.png)

Fix x at $(0,1,2)$ and exchange the y lists $(1,2,0)$ and
$(2,0,1)$. The x and y lists are known exactly. Mixed probes
at slopes 1 and $c$ have independent error at most $\epsilon$ per
reading in either world. For one unlabeled list the smallest common
error is half the minimum over matchings of the maximum displacement.
One can sort and match on the line, or check all six matchings.
The two-probe threshold for this rotation is

$$
 d(c)=\min(|c|,|c-1|,1).
$$

Slope 1 alone forces every transposition to need at least $1/2$.
The same swap of the first two y entries works at $1/2$ for both
slopes for every $c$. Thus a rotation can hide without any swap
**exactly when** $d(c)\le\epsilon<1/2$. For $c=1.2$ that starts at
.2. Keeping the y labels instead raises the rotation threshold to
$\max(1,|c|)$, or 1.2 in this example. A swap is then already
possible. The difference in slopes alone is insufficient because
$c=0$ repeats y.

[Lean](LinkWindow.lean) covers integer-scaled rational slopes and
errors. The threshold formulas extend by continuity of finite minima
and maxima. We also [enumerated](cost240.json) 501 rational slopes
from -2 to 3. This is a synthetic control. The noiseless observation
that four distinct planar projections suffice for three points is
an instance of [Heppes' theorem, stated by Fraiman, Moreno and
Ransford, Theorem 1.1](https://arxiv.org/pdf/2201.07628#page=2).
It does not supply these particular noise thresholds.

## Verification and next test

[FormalGen and Lean 4.35.0](verify240.json) checked 18 named
theorems and 216 arithmetic comparisons. The [source generator](witness240.py)
ties the Lean literals to the six measured histories. The spectral
calculations, exhaustive searches, replay policy and graph construction
are computational checks. The directory's strict audit concerns
the existing two-mechanism chain. It does not certify the spectrum.

Use the [238 environment](PREDICT238.md) with SciPy, managed
disk Scratch and one numerical thread. From this directory run

~~~bash
set -e
for part in levels companion forecast gas match inspect extend cost witness select verify figure choice
do
    bash ../compass_cpu.sh "${part}240.py" --check
done
bash ../compass_cpu.sh -m unittest -q test_240 test_239 test_238 test_237 test_236 test_235 test_234 test_233
bash ../compass_cpu.sh ../../../../../FORMALGEN/cli.py audit . --strict
~~~

Next freeze the rule that starts with 7 and buys 6 only on a
possible parity collision. On unfamiliar waves, score all replies,
the number of purchases, and any unresolved ties after both probes.
A stronger test is to predict the need for that second measurement
from cosine intervals alone before either angular list exists.

carrier: catalytic_tape
geometry: feasible catalogues of three rows with two split-prime coordinates
tape-native loop: restore signed observations from the frozen records and compare digests
repro: bash ../compass_cpu.sh verify240.py --check
hardware dependency: none
