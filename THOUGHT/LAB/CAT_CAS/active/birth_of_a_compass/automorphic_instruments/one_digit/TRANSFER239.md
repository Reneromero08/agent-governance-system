# When a complete record still loses the link

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify239.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer an association code to higher Picard wave levels
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bind split-prime contrasts from reconstructed Gaussian lifts
OFF-FRAME: tests a supplied instrument and supplied angular readings

**The three-symbol rule failed on both new groups.** In each,
28 of 560 triples still had two or more possible links even when
the recorder sent both permutations in full. Improving the resolution
of that same record cannot distinguish the links. Recording something
on the other side of the match does help.

![Three conflict matrices as the sample grows](TRANSFER239.png)

## Which waves?

We reconstructed 16 higher numerical candidates in the G symmetry
class of the Picard group. This extends the [earlier experiment](PICARD230.md).
It uses the two conjugate lifts of the scalar odd wave from
[De Clerck, Hartnoll and Yang, section 5](https://arxiv.org/pdf/2507.08788#page=21).
No external form catalogue entered the test. The measured quantities
are angular log magnitudes at real part 6 from reconstructed lifts,
away from the critical line. This is a model of finite information
about prime weights. There is no observation of a physical black hole.

The [scan](scan239.py) varied the spectral parameter from 25 to 37
in increments of .04, polished local minima of a two-height sine
residual, and kept values below .00001. It precomputed the kernel
by translating the integral for the scaled Bessel function to
imaginary height 1.29. The last three G entries of [Aurich, Steiner
and Then, table 1](https://arxiv.org/pdf/gr-qc/0404020#page=18) were
recovered to eight decimal places. Above 27.2 the [candidate list](scan239.json)
runs from 28.367412822 through 36.663061661. Separate solves using
the original Bessel tables with cutoffs 20 and 23 checked the results.
All recorded residuals, interpolation checks and differences of spectral
estimates were below 5 times 10^-13. A scan can miss levels. A small
residual alone proves neither existence nor completeness.

The [cosine check](cosine239.py) used only the spectral centers as
wave input. It built separate enclosures for five coefficients of
the even companion and the two weight differences. This assumes that
the normalized companion exists within 10^-7 of its center, the stated
Hecke relations and coefficient bounds hold, and the instrument
allowances apply. The first registered grid gave rank 264 of 265 at
the solver tolerance. We kept that failure in the [receipt](low_cosine239.json)
and raised the grid from 23 to 26 without changing the cutoff or
threshold. Both groups passed on the revised grid, with every
reference box inside the allowed bands even after stress.
The [upper reference](high_cosine239.json) used the same correction.
No reference coefficient entered a decoder. The odd reconstruction
and angular series truncated at radius 68 remain numerical.

## One message for a triple

Alice has paired measurements of the differences x at 2+i and y at
3+2i. Bob sees the x and y columns separately, plus two mixed lists
at positions 0 and 5. Each mixed probe measures y plus a known
multiple of x with a bounded error. All four lists are shuffled
independently. One relative orientation applies across the lists.
The [reader](read239.py) retained every feasible matching under
the [10 ppm assumptions](SUPPORT236.md). Polygon intersections
and elimination agreed on every component. Signs were resolved on
all triples. The question here is which x belongs to which y.

At acquisition, a recorder knows the associations from y to each
mixed list. Sort by interval midpoint for y and by value for the
mixed lists. Each ordering is one of six permutations, giving
36 possible records. The [old rule](PREDICT238.md) sends a single
symbol for the entire triple, indexed by the first permutation in
lexicographic order from the table (0,1,2,1,2,0). No label is
attached to an individual level. The decoder also has the observed
lists. Different triples can reuse the same message.

For any one observation connect two records if they allow different
links. When one record allows two links it has a loop. Even an
unlimited alphabet cannot separate a record from itself. The table
below counts distinct conflicts after accumulating observations.
Each off-diagonal conflict appears twice in the picture.

| Cumulative observations | Different-record conflicts | Loops | Largest clique and minimum colors after dropping loops |
|---|---:|---:|---:|
| Old six levels | 14 | 0 | 3 |
| Through the first six lower levels | 14 | 0 | 3 |
| Through lower level seven | 117 | 18 | 12 |
| Both new blocks kept separate | 129 | 25 | 12 |
| Add mixed triples | 630 | 36 | 36 |

The first failure was lower case 65 when the seventh candidate
arrived. The upper group alone first failed at its sixth candidate.
The [online control](graph239.json) froze old colors, then used the
least available color at each newly participating rank pattern.
It reached eight colors and still had 33 conflicts, including 25
loops. Offline coloring needs 12 colors for the accumulated simple
graph there. **With loops retained no proper coloring exists.**
The frozen table was assigned before new observations. The online
control can see edges revealed at that arrival. Neither assigns
permanent colors to individual waves. The [mixed cases alone](review239.json)
produced all 630 distinct pairs and all 36 loops, across many histories.

## What could the instruments recover?

Counts below require the message to separate **every** rival link
on those measured lists. Each block contains both lifts of eight
levels and every three-lift subset. The mixed set uses lifts from
both blocks. The 4,960 nominal triples exhaust the subsets of the
32 new lifts. They share measurements and are highly dependent.

| Available association information | Lower / 560 | Upper / 560 | Mixed / 3,840 |
|---|---:|---:|---:|
| Lists alone | 438 | 476 | 3,096 |
| Frozen three-symbol record | 532 | 532 | 3,650 |
| Full y record, both permutations | 532 | 532 | 3,658 |
| One direct parity bit with access to both x and y | 558 | 560 | 3,812 |
| Separate recorders, two x messages and six y messages | 560 | 560 | 3,838 |
| Separate recorders, four x messages and six y messages | 560 | 560 | 3,840 |

* **911abe6e8** froze the [original protocol](TRANSFER_PLAN239.md).
  The [lower results](low_binding239.json) led to the next rule.
* **76ea3bc14** sealed the [split protocol](SPLIT_PLAN239.md)
  before any upper angular data. The [upper results](high_binding239.json)
  confirmed its 560/560 prediction. Reversing Bob's frame kept the
  same counts. Under the shifted readings, upper direct parity fell
  to 558 and the split rule retained 560. On nominal readings direct
  parity alone therefore ties the split result with a different
  access requirement.
* **e0282459e** froze [the pair forecasts](pairs239.json) before the
  [mixed comparison](mix239.json). The mixed set reuses all levels.
  Here the predictions diverged. Pair detection was exact. The
  two-by-six repair failed twice. The last row was fitted **after**
  those failures. It has no unseen test yet.

For the actual transmitted message, a guarantee can be unnecessary.
On the mixed nominal triples the frozen rule decided 3,654 links
and direct parity 3,824. The full y and split rules had the same
actual and guaranteed counts. Under stress those actual counts
were 3,654, 3,822, 3,658 and 3,838 respectively. Each true matching
remained feasible. The decoder withheld ambiguous answers.

## Why exactly 28, and then 182?

The [pair test](pairs239.py) uses source links before erasure. Swap
two y packets together with both of their mixed reports. Try Alice
following x or following y. If both resulting rows are feasible,
the y record is unchanged, but the x to y link has changed. Adding
any third lift preserves this ambiguity. The new rank numbers can
change, but they change identically in the two explanations.

Each block has two such disjoint pairs related by conjugation.
Each pair can accompany 14 other lifts, giving 28 triples. Across
the blocks there are four additional pairs. Each within-block pair
appears in 16 mixed triples and each cross-block pair in 30.
Two triples contain two flagged pairs, so the union has size
4 times 16 plus 4 times 30 minus 2, or **182**. All 182 indices
matched the actual full y record failures, with no extras or misses,
both nominally and under stress. This check uses the original
association and cannot be applied unchanged to damaged archives.

![Where two pairs overlap, parity cannot separate four links](PAIRS239.png)

The two exceptions for the split rule were exactly those two
double counts, cases 2603 and 2830. They are conjugates. In 2603
the first ambiguity involves similar y readings, the second
similar x readings. Four links fit the same two y permutations.
The extra x bit puts two links on each side of the parity split.

## What information must cross the boundary?

Let p map x ranks to y ranks, and u map y ranks to the first mixed
order. The x recorder sees u composed with p. Sending its parity
and all of u lets the decoder recover the parity of p, since
permutation signs multiply. This uses no feedback. A joint recorder
that already sees p can send its parity directly, or all six values
of p for guaranteed recovery on arbitrary triples.

For fixed u and a single projection, connect x to y when their
rectangle meets the assigned strip. Two distinct matchings of the
same parity on three rows differ by a three-cycle, so together they
trace a six-cycle in this bipartite graph. Conversely such a cycle
provides two matchings of equal parity. Ruling this out for every u
is a cheap sufficient check. Dropping Alice and the second mixed
list, position 0 certified 552 lower and 540 upper triples, above
the 90 percent upper target. Position 5 certified 558 in each.
See [lower](low_cycle239.json) and [upper](high_cycle239.json).

**A sharp finite cost.** Require fixed separate encoders, each
seeing only its own two permutations to the mixed lists. The
decoder has all the readings. At lower 74 the x input can stay
at the identity for both lists while y takes each of six
permutations on both lists. Those six answers require six y
messages. At mixed 2603, hold y at identity and vary x through
four permutations, again identical across the two lists. Four
different answers require four x messages. The two histories
need not coincide since the encoders are fixed.

Send the first y permutation. For x, send the entry of
**(0,1,2,3,3,0)** indexed by its first permutation in
lexicographic order. This separates all 11 conflicting x pairs
when y agrees. The [certificate](certificate239.json) checks all
nominal triples and controls, 12,160 evaluations including repeats.
This gives **24 possible message pairs**, or five bits at fixed
binary lengths, for these observations. The lower bound concerns
alphabet sizes. It says nothing about average length or interaction.

**Where it breaks.** A [synthetic example](limits239.json)
using the same final scalar error widths has exactly two matchings
for the supplied y record. The compatible y positions by x row
are {1,2}, {2,3}, {3,1}. No two-row exchange works, but rotating
all three rows does. Pair detection therefore has no general converse.
A second example uses distinct centers 0, .001 and .002 in all
columns. Every association fits. Holding either recorder fixed
requires six messages from the other, so the worst case in that
free model is **six by six**. These examples need not be realizable
by automorphic forms.

## A correction to the previous interpretation

[Replaying 238](review239.json) isolates why reply exposure scored
17 and clean exposure 15. On faint cases 12 and 17 the clean rule
chose 6 twice. The reply rule chose 1 and 3, respectively, and
both succeeded. Neither winner met the proposed zero-value pruning
condition. The earlier 11 counterexamples concerned candidate readings
on 10 cases. They establish a flaw in pruning. The two extra wins
came from ranking. Matching hindsight on this sample gives no general
optimality guarantee. The [497-bit theorem](CAPACITY238.md) concerns
a different task, preserving every future consistency answer for two
specific repeated projections.

## Verification

[Lean](PacketRanks.lean) checks explicit integer coordinates
against the supplied boxes and strips for the six and four witnesses,
the conditional separate-message lower bounds, permutation facts,
the coloring on the supplied edges and the dense example.
[FormalGen](verify239.json) verified 11 theorems and 43 comparisons.
The [reduction](certificate239.py) ties the constants to measured
histories. The fits, spectral assumptions, enumeration and graph
construction remain separate. The strict audit concerns the existing
two-mechanism chain.

Use the [238 environment](PREDICT238.md), managed disk Scratch,
single numerical threads and Lean 4.35.0. From this directory run

~~~bash
set -e
bash ../compass_cpu.sh scan239.py --check
for g in low high
do
    for part in wave cosine read cycle binding
    do
        bash ../compass_cpu.sh "${part}239.py" "$g" --check
    done
done
for part in graph pairs mix
do
    bash ../compass_cpu.sh "${part}239.py" --check
done
for part in certificate limits review verify figure
do
    bash ../compass_cpu.sh "${part}239.py" --check
done
bash ../compass_cpu.sh -m unittest -q test_239 test_238 test_237 test_236 test_235 test_234 test_233
bash ../compass_cpu.sh ../../../../../FORMALGEN/cli.py audit . --strict
~~~

The next prospective test should keep the four-by-six table fixed
and look for a three-cycle without a pair warning on new levels.
In particular the x code merges ranks 0 with 5 and 3 with 4.
A single conflict inside either pair defeats this code.

carrier: catalytic_tape
geometry: feasible catalogues of three rows with two split-prime coordinates
tape-native loop: restore signed observations from the frozen records and compare digests
repro: bash ../compass_cpu.sh verify239.py --check
hardware dependency: none
