# Where should the Compass measure next?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify238.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose a third prime probe before seeing its reply
BRANCH_STATUS: OPEN
OFF_MOONSHOT: forecast frame and association recovery on Gaussian prime contrasts
OFF-FRAME: tests a supplied instrument and supplied angular readings

**The preselected probe found all 17 directions available from
a single further list in the main test.** It could guarantee nine
before seeing the reply. For the other eight the reply itself mattered.
The best fixed probe resolved 12. Of the 192 cases, 45 remained open.
This is a comparison of six settings in a Gaussian character model.

![Third-probe scores and the two predictions for Fresh 12](PREDICT238.png)

## What we learned from Neon's suggestion

In [Fresh 12](GEOMETRY237.md), probe 6 exposed the contradiction
even though each pair of probes fitted the reversed frame.
Would an observer who had seen only 1 and 2 know to choose 6?

It chose **7**. In the [exact forecast](replay238.json) the middle
of the three readings after sorting must be positive in the forward
frame and negative in the reversed frame. The intervals are already
expanded for the error. In the forward frame the middle reading is
at least 0.6634. In the reversed frame it is at most -0.7048.
The observation was 1.2643. The replies at 3, 4 and 6 also ruled
out the mirror, but each of those instruments could have returned
an ambiguous list. Only 7 was guaranteed. This example is retrospective.

A second question asks whether a probe can ever resolve a direction.
For possible reply sets $R_+$ and $R_-$, assuming both frames are live,

| Geometry of the full replies | Consequence at this history |
|---|---|
| Disjoint | Every allowed reply decides the direction. |
| Overlap but unequal | Some replies decide and others leave both directions possible. |
| Equal | No reply alone can decide the direction. |

Equality is specific to this decision and this step. A query can
still improve a later choice by shrinking the latent sets.

The test using distances between **clean** predictions has a subtle
asymmetry. Separation by more than twice the allowance suffices for
a guaranteed decision. Mutual containment after adding twice the
allowance does not make a query worthless. Take clean values 0 and 1,
each with error 1. Their allowed responses are $[-1,1]$ and $[0,2]$.
Either model can imitate the other's center. The reply $-1$ still
selects the first model. [Lean](ThirdProbe.lean) checks this example.

The same issue appeared in **11 candidate replies across 10 fresh
triples**. Each was decisive despite mutual containment. The
[second calculation](review238.py) verified continuous containment in
both directions, matching every clean projected box into one opposing
box expanded by twice the error. These are measurements over the full
bank, not 11 additional wins for the chosen policy.

## A measurement is an unordered list

Each row is represented by the two conjugate weight differences
$x$ at $2+i$ and $y$ at $3+2i$. Alice retains their pairing. Bob
has two independently shuffled columns and two shuffled mixed
projections. His relative orientation is unknown. The [instrument
bank](bound236.json) and [10 ppm error accounting](SUPPORT236.md)
supply slopes $c_j$ and absolute tolerances $E_j$ in ticks.

For each orientation enumerate all assignments of Bob's lists to
rows and all matches to Alice. Keep each nonempty polygon for each
row. A component consists of the three polygons sharing that discrete
choice. Predict $y+c_jx$ in Bob's frame from the vertices, expand by
the probe allowance and keep the integer ticks. Within that component
a row's projection fills its interval by convexity. Rows are independent
once the assignments are fixed. A candidate reply is any permutation
of a triple from the resulting box. Take a union over components.

For two boxes $A,B$ implying rival answers compare the intervals
$[l_i,u_i]$ and $[a_i,b_i]$ of their expanded replies. Define

$$g(A,B)=\min_\pi\max_i\max(l_i-b_{\pi(i)},a_{\pi(i)}-u_i).$$

The score is the least $g$ over all rival pairs divided by $2E_j$.
The [reader](predict238.py) maximizes it, breaking ties by index.
For integer intervals a positive score is equivalent to disjoint
sets of allowed replies. In one direction each matching has a
strictly separated coordinate. In the other, one matching overlaps
everywhere, and choosing the larger lower endpoint at each position
constructs a common integer list. Negative scores rank overlapping
instruments heuristically. They are not probabilities.

For the [exposure controls](expose238.py), sweep boxes of integer
triples along each coordinate and count union points once, including
permutations. One score uses clean center ticks outside the other
side's projections enlarged by twice the tolerance. The other
uses each side's attainable noisy replies outside the other reply
set. Prefer guarantees, then the larger minimum exposed fraction
across the two frames. Neither count estimates a distribution over
physical states. The [exact scoring order](PLAN238.md) was frozen.

## Evidence on fresh measurements

The [registration](register238.json) and [plan](PLAN238.md) are at
383fb2bfd. During pilot generation a containment check caught incorrect
pruning of negative margins. For concentric intervals of widths two
and six the cross-endpoint gap can be -4, below minus the narrower
width. [Correction](repair238.json) 019521a32 removed that shortcut
before generating the third readings. The original seed, observations,
objective and signed score were retained. Dropping a contained box
within one target is safe by monotonicity. The tests compare against
all pairings on 180 small random families.

The [pilot and decisions](pilot238.json) were sealed at 557c26e70.
Only then did [the producer](bank238.py) synthesize the other six
settings for each new character triple. An independent reference
evaluated prime differences and checked all intervals and the true
row matching. The seed and the entire protocol are public. This
is procedural blinding. The Picard controls reuse existing readings.

All entries after the first two columns are **additional** correct
decisions among those still open. No wrong direction was released.
The stress rows reuse the same measurements shifted by 9.49 ppm in
log units toward zero under the original allowance.

| Sample | Open after two | Best fixed | Uniform mean | Signed gap | Clean exposure | Reply exposure | Any one | Guaranteed by gap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Balanced, 96 | 15 | 8 | 35/6 | 9 | 9 | 9 | 9 | 8 |
| Faint, 96 | 47 | 7 | 16/6 | 8 | 6 | 8 | 8 | 1 |
| Primary combined, 192 | 62 | 12 | 51/6 | 17 | 15 | 17 | 17 | 9 |
| Balanced, stress | 18 | 9 | 42/6 | 10 | 10 | 10 | 10 | 10 |
| Faint, stress | 62 | 10 | 21/6 | 10 | 8 | 11 | 12 | 0 |
| Transfer, 96 | 12 | 1 | 2/6 | 1 | 1 | 1 | 1 | 1 |
| Transfer, stress | 12 | 1 | 2/6 | 1 | 1 | 1 | 1 | 1 |

The two main groups used the development-selected prefix 0 and 5.
The strongest fixed choices differed, 7 on balanced and 1 on faint.
The best single fixed choice across both was 1. On the [primary
comparison](grade238.json) the baseline 130/192 rose to 147/192
with signed selection. Per attempted query the additional cost is
three angular pairs for a whole new list. No decision gain from using
the exact polygons over their coordinate boxes **during planning**
was found. Both used joint polygons in the final decision.
The 1 and 2 transfer and the two missed faint stress cases temper the
main result. The superiority of one planning method is not universal.

The [original 236 replay](replay238.py) keeps the actual two positions
of each prior case. Across the six groups, 76 cases had been withheld
at nominal readings. Five admitted a decisive third choice. The signed
rule found four, either exposure score found five, and only one choice
was guaranteed by the signed rule. Those are reused examples, separate
from the main test.

## When a different question matters more

Two competing explanations can share the **same unordered catalogue
of latent pairs in Bob's frame**. Intersect the two rows' polygons
under each possible row correspondence. If one correspondence works
throughout, any later anonymous measurement that depends only on that
catalogue can give the same result under both explanations. Even an
adaptive observer can follow an identical response sequence. This
is a worst-case obstruction in the free model. It does not exclude
lucky responses or other channels sensitive to additional weights.

In the primary run 39 of 62 open cases admitted such a collision.
A [second instrument](ask238.py) chose one y packet and took one
additional angular pair while retaining which packet had been measured.
It resolved **24/62**, including the same 17 and seven more. Five
of those extra cases had shared catalogues. The extra information
is the address. This requires access to a packet and costs two
magnitudes plus that access. The simulator uses the hidden mapping
to deliver the requested reading and never to choose the address.
It cannot recover a lost address from archival lists alone.

### The Picard binding question

On 220 overlapping triples of twelve lifts of six reconstructed
Picard levels, the direction was already known. We checked which
x and y entries belong together. The two projections left 20
ambiguities. Every one admitted a shared catalogue. All six anonymous
choices failed on every one. A preselected measurement on a named
packet guaranteed and recovered all 20 links. Its sign alone sufficed
on retrospective review. These are reused numerical wave reconstructions.
They do not test physical black holes.

Can the observer store a small association record instead?
A [single parity bit](parity238.py) relating y to the first pilot
resolved 18/20. The second gave 16/20. Inverting that bit flipped
every one of those decisions. Packet integrity is an assumption.

A sharper **retrospective** result uses the two permutations from
sorted y positions to sorted pilot positions. Sort y by interval
midpoint. No ties occurred on the tested rows. Allow a fixed encoder
that sees only those two permutations, with the measured lists
available to the decoder. Make a vertex for each permutation pair
and an edge if two pairs support different x to y links under the
same observations. This uses the [zero-error side information
coloring argument](https://ieeexplore.ieee.org/document/1055607/).
Only differing targets need separation here.

Index permutations in lexicographic order from 0 to 5. Cases 57,
138 and 136 give the three edges among $(0,0),(1,1),(2,4)$.
Any two-symbol code confuses two of them. Send the symbol indexed
by the **first** permutation from the table $(0,1,2,1,2,0)$.
It separates all 14 edges. The [same table](colour238.json) also
worked on the stress replay. Three possible messages, or two bits
at fixed length, are necessary and sufficient for this restricted
channel on these feasible sets. The original association must exist
at recording time. An encoder that sees more information, a different
family of levels or a different error law changes the problem.

## Verification and replay

[Review](review238.json) covers 796 histories including stress,
1,116 candidate choices and 186 addressed queries. The second
decoder eliminates coordinates directly and checks actual outcomes.
It also checks the positive guarantees by interval intersection.
[FormalGen](verify238.json) checked 15 Lean theorems and 56 arithmetic
comparisons. [Lean](ThirdProbe.lean) covers the conditional support
laws, false pruning, the supplied 14-edge graph, the projection
identities and bit comparisons. The numerical inputs, enumerations,
simulations and count derivation are separate. The strict FormalGen
audit checks the existing mechanism chain.

The [exact memory report](CAPACITY238.md) closes the prior nine-bit
gap for preserving all possible future reports. The experiments here
ask a cheaper question about one decision. A useful next test is to
freeze a rank code before selecting unfamiliar levels and check for
new edges that force an extra symbol.

Use the environment from [237](MEMORY237.md), including disk-backed
managed Scratch, python-flint, NumPy, Matplotlib and Lean 4.35.0.
Run from this directory.

~~~bash
set -e
for part in freeze pilot bank grade replay review parity colour capacity audit verify figure
do
    bash ../compass_cpu.sh "${part}238.py" --check
done
bash ../compass_cpu.sh -m unittest -q test_238 test_237 test_236 test_235 test_234 test_233
bash ../compass_cpu.sh ../../../../../FORMALGEN/cli.py audit . --strict
~~~

carrier: catalytic_tape
geometry: feasible catalogues of three rows with two split-prime coordinates
tape-native loop: restore signed observations from the frozen records and compare digests
repro: bash ../compass_cpu.sh verify238.py --check
hardware dependency: none
