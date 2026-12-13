# When should the Compass ask for help?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_consult.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 decide when another observer can improve an inquiry
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite simulated observers with anonymous sign panels

**The reader learned to buy information selectively.** At a fee of 1/32
of a repair it asked in 15.19% of cases. That was worth 0.094 percentage
points over declining every time and 2.160 points over asking every
time. A simpler reader that ignored the overlap between two questions
came within 0.0045 points. The experiment leaves that difference unresolved.

The stronger finding is exact. **Two families can agree on the complete
joint scores for every pair of questions and disagree about the value
of a third choice.** Given only those pair summaries, a solver inferred
the two possible explanations and found a measurement that separates
them with a single binary reply.

## What the third question reveals

In the [earlier task](../steering_inquiry/README.md) the reader knew
all but one entry of its memory rule. It needed three consecutive
matches with one of eight candidate rows to expose that entry. A site
splits the candidates by their predictions. The next fair answer
keeps one of the two sides. For a specified first question, the
score counts how many of the eight possible answer strings can
expose the entry when later questions are chosen optimally.

Consider three first questions A, B and C. A second reader can see
the next panel early. Four equally likely panels give the following
scores in each family. The rows within each family are alternatives.
A row on one side has no implied correspondence to the other side.

| Family 1 panel | A | B | C | Family 2 panel | A | B | C |
|---|---:|---:|---:|---|---:|---:|---:|
| 23 | 6 | 6 | 6 | 60 | 8 | 8 | 8 |
| 30 | 6 | 8 | 8 | 53 | 8 | 6 | 6 |
| 54 | 8 | 6 | 8 | 29 | 6 | 8 | 6 |
| 86 | 8 | 8 | 6 | 27 | 6 | 6 | 8 |

The panel numbers encode the middle split as an eight-bit mask.
Take **any two questions**. Each pair of possible scores occurs exactly
once on both sides. A single fixed action gives 28 wins out of 32.
One reliable bit lets the other reader choose between two agreed
actions and raises this to 30 in either family. Now allow a third
action. Family 1 still has a panel where all three score six. Family
2 has a perfect action on every panel. Their ceilings are **30 and
32**. An extra choice is worth zero or 1/16 of a repair even with
indistinguishable pair summaries. A fee strictly between those values
forces opposite decisions.

These are selected examples. All the columns came from stream 3000
in the archived simulations. The first three splits are sites 0, 2
and 6 on sensor 5, restricted to the original eight candidates. The
last panel reuses these same splits. Each middle panel permits just
one designated site. [Locations and masks](worlds.json) and
[Lean evaluation](Families.lean) make the selection explicit. The
combination of panels, access rules and memory history was designed
for this test. There is no claim about its natural frequency.

### The cube of possible scores

Use 0 for a score of six and 1 for eight. Each joint score vector
is a corner of a cube. Dropping one coordinate merges the ends of
each edge in that direction. The supplied histograms say that the two
counts on **every edge sum to one**. Pick a count for corner 000.
Its neighbors must take the opposite count. Repeat along the edges.
Exactly two tables survive. They occupy alternate corners.

The [inference code](invent.py) receives only the histograms and
nonnegative integer counts. It tries each possible origin count,
propagates the edge sums and checks every constraint. It searches
subsets of scores to find the smallest distinguishing observation.
On these tables it requires all three scores from **one common panel**.
Of the 256 Boolean functions on three bits it found exactly two that
identify the family with certainty. They report whether the number
of perfect actions is odd, or the reverse.

There are two distinct messages here. A **calibration bit** identifies
which family generated a common observation. A **recommendation bit**
chooses between two actions on a new panel. The first message cannot
select among three actions on the next panel. The observer that
generates the calibration bit needs access to all three scores,
which requires additional computation or matched interventions.

[Edges.lean](Edges.lean) proves in every positive dimension that the
unit edge sums admit exactly the two parity classes, and any binary
encoder that identifies the class on every draw agrees with parity
up to flipping its output. The edges here describe information lost
by omitting a score. The earlier four-port cube describes signed
permutations. Both use binary coordinates. Their axes have different
operational meanings.

### Building the sign panels

The [follow-up](GENERATE.md) also asks whether such score patterns
can actually arise from available questions. In dimension n, use
all 2^n binary rows, with n initial coordinate questions, one middle
split, then n−2 further binary questions. The generator permits any
nonzero linear parity test in those last positions. This expands the
instrument family beyond the measured panels.

1. Start with a middle parity test involving at least two coordinates.
   Each first coordinate and this test divide the rows into four equal
   parts. To target a nonempty set S of low scores, choose a test with
   odd intersection with S. For a proper subset use one axis inside and
   one outside. For all axes use three.
2. Exchange the middle signs of row zero and the row with ones precisely
   in S. For an axis outside S the two rows were in the same half, so
   the four counts stay equal. For an axis in S two branches each
   lose one row and two each gain one. They cannot cover more than
   2^n−2 answer strings even with adaptive continuation.
3. Complete the first coordinate and original parity test to a basis
   using n−2 linear tests that agree on the exchanged rows. Such tests
   lie in the subspace orthogonal to the row difference. The original
   parity test lies outside this subspace. The first two functionals
   span a plane that intersects it in a line, leaving n−2 independent
   directions to add. Before the exchange, every answer string occurred
   exactly once. The swapped rows share all tail bits, so the new
   addresses either trade places or duplicate two existing addresses.

[Executable checks](generate_worlds.py) enumerate every requested
profile in dimensions three through ten, test the actual question
strings against the prefix bound and recover both hidden populations.
That is 2,040 generated panels. [Results](generated.json) include
the capacity for each menu size, the recovered supports and hashes of
the question sequences. These finite runs check the construction.
The arbitrary-dimension Lean result covers the edge equations and
binary encoding. It does not formalize the panel generator.

With k distinct choices available and k < n, the chance all score
low is 2^(−k) in either population. With all n choices it is zero
in one population and 2^(1−n) in the other. The difference in repair
probability falls as 2^(2−2n). The certainty distinction persists
as its mean value shrinks.

## When is the message worth paying for?

For two nominated first questions let X and Y be their scores,
measured on the same possible future. A perfect recommendation
earns the better of the two on each future. Its gain over using
the better fixed member of that pair is

```
min(E[max(X − Y, 0)], E[max(Y − X, 0)]).
```

A bit error with probability p after correcting inversion costs
p times E[|X − Y|]. Both terms use the same units. [Advice.lean](Advice.lean)
proves the comparison with a fee using integer totals. It also proves
that a fair independent bit cannot help and that an agreed list of
actions attains the full optimum exactly when it contains at least
one best action for each world.

The [buyer](policy.py) estimates the means of X and Y by first split
size, and their absolute difference by how the two splits intersect.
The estimated payoff for a pair is half the sum of these two means
plus half of (1−2p) times the estimated absolute difference. The buyer
compares the best pair with the best single across the whole menu.
If the estimated gain strictly exceeds the fee, it asks. The score
is divided by eight to express the fee in units of one repair.

An [additional control](worlds.py) recovers the preceding 15/16
versus 16/16 example. A constant message leaves the ceiling at 15/16.
Three more families each give every individual question four eights
and two sixes. The table lists best wins out of 48 as communication
provides a choice among more first actions.

| Where an action can lose | Fixed | Two choices | Three choices |
|---|---:|---:|---:|
| All actions lose together | 44 | 44 | 44 |
| One loses at a time | 44 | 48 | 48 |
| Some panels have a unique winner | 44 | 46 | 48 |

In the middle row any two panels share an optimal action. There is
no single optimal action across all six. Merely searching for two
incompatible futures would miss this value of communication.

## Prospective test of the purchase decision

[Protocol](PROTOCOL.md) · [Fit](fit.json) · [Locked orders](locked.json) ·
[Scores](scores.json) · [Paired intervals and breakdown](results.json)

The training and comparison policies use separate banks of 384
archived streams each. The test uses 192 new streams of 32 triples
each. One synthetic history per stream selects eight eligible rows
from 96. Each triple is evaluated with 4 or 16 first sites, 1, 2,
4, 8 or 16 middle sites, and four communication lines. There are
6,144 triples and 245,760 paired conditions. The 40 conditions per
triple share inputs. The unit of resampling is the whole stream.

Each line has 32 common pilot bits per stream. The buyer gets the
observed error count. The rate itself stays hidden. The sender
knows the nominated partitions in its own chart and sees the
available middle splits early. The buyer commits to the purchase
and the two possible actions before delivery. The evaluator
integrates over fair answers and the channel exactly. Calibration,
shared correspondence, ordinary observations and computing the
message are excluded from the marginal fee. The two parties are
simulated policies with a supplied common task.

| At 1/32 per reply | Asked | Repair probability | Net after fees |
|---|---:|---:|---:|
| Compass | 15.19% | 93.116% | 92.641% |
| Never | 0% | 92.547% | 92.547% |
| Always | 100% | 93.606% | 90.481% |
| Gate using menu widths and pilot band | 10.00% | 92.930% | 92.618% |
| Gate also using best split size | 13.73% | 93.052% | 92.623% |
| Buyer ignoring overlap | 13.16% | 93.048% | 92.637% |

The [primary comparison](summary.py) passed. Paired 95% intervals
from 10,000 whole-stream resamples were +0.067 to +0.121 percentage
points against never and +2.125 to +2.194 against always. The
stronger criterion failed. The difference against the buyer ignoring
overlap was +0.0045 points with an interval of −0.0077 to +0.0168.
These intervals describe this simulation with the fits held fixed.

* All 37,335 purchases occurred with only one or two middle sites.
  When both menus had all 16 sites, acting alone already achieved
  99.923%. With a clean line, always asking raised gross repair to
  99.939% and lost value after costs.
* The buyer made zero purchases in 61,440 independent-bit conditions.
  On the line with 25% flips it asked 361 times and lost 0.0067 net
  points against declining. It corrected fully inverted pilots and
  achieved the same payoff as on the clean line.
* At fees of 1/256, 1/64, 1/32 and 1/16 it asked 50.04%, 31.33%,
  15.19% and 0% of the time. Net scores were 93.390%, 92.977%,
  92.641% and 92.547% respectively.

## Reproduction and limits

The [tape receipt](tape.json) records 603,979,776 shared simulated
reads with restoration and no decoding failures. The simulator
programs the public sign orientations. The width restrictions,
candidate history and fair signs are experimental choices. The
pricing study does not show that independently trained agents will
converge or that real-world uncertainty is always cubical.

Use Python 3.14.4, NumPy 2.3.5 and Lean 4.35.0 with the Lab's
FormalGen package. From this directory run

```sh
python3 -B run_consult.py check
python3 -B run_consult.py audit
python3 -B run_consult.py replay
sha256sum -c SHA256SUMS
```

Check follows the source graph, recalculates summary statistics and
recorded examples, repeats 29 Lean checks and runs 14 tests.
Audit adds all generated panels and an [independent reconstruction](audit.py)
of the orders and outcomes with actual final columns. Replay also
regenerates the fits, measured test bank, orders and delivery. The
[proof receipt](proofs.json) combines FormalGen's static audit and
statement locks with direct Lean checks and dependency lists.

## Next step

Replace the exact score histograms with sparse paid observations.
Make the reader decide whether to spend enough to test several
actions on a common panel. Measure how long it takes to distinguish
real shared structure from sampling noise and how often it declines
to choose between indistinguishable explanations.

carrier: catalytic_tape
geometry: joint repair scores, cube projections and message capacity
tape-native loop: borrow, restore, infer a missing comparison, price it, verify
repro: python3 -B run_consult.py check
hardware dependency: none
