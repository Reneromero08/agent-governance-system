# Arithmetic from anonymous marks

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_stride.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 discover a measurement order and Q34 transfer geometry between anonymous observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two privately labeled readers on a fixed-count synthetic clock

**Two readers learned a common midpoint rule even when the starting
point and the length of a step changed on every trial.** Both had
eleven site names in unrelated orders. They trained on different
words. After two trusted matches they could translate the other
nine names by repeatedly applying their own tables.

The [previous experiment](../lost_origin/README.md) gave the Compass a
circular order, three explanations and the conditional probabilities
for each. Here the [learner](relations.py) gets paired masks alone.
It can compare co-occurrences of one, two or three sites, keep a
histogram of counts and search for compatible bijections. It gets no
group list or clock arithmetic. A later [operation search](operations.py)
assumes a symmetric, idempotent binary rule that respects those
bijections. The search template, the calibration pairing, and the
physical decoder for the intervention test are supplied.

## A single direction hidden from pairs

On each trial eight of 22 sites are uniformly high. The first reader
sees one component of eleven. The second sees either component with
equal probability and a fresh transformation, except in the
independent control. Both readers use the same noisy sensor as
before. Their site names are independently shuffled once per device.

| Transformation | New directions at pair order | At triple order | Compatible maps after triples |
|---|---:|---:|---:|
| Turn · random start | 4 | 10 | 11 |
| Flip · random start and direction | 4 | 5 | 22 |
| Stride · random start and any nonzero step | 0 | 1 | 110 |
| Shuffle · any permutation | 0 | 0 | 39,916,800 |
| Free · independent words | 0 | 0 | No shared map |

The directions are ranks of the [projected cross moments](METHOD.md).
Under Stride, any two distinct sites land uniformly on two distinct
positions. Yet the **165 triples split into two classes**. The 55 with
a midpoint stay together, as do the 110 without one. The surviving
one-dimensional signal separates those classes in the two private
alphabets. Counts alone separate Shuffle from Free in this family.

No adaptive strategy limited to five individual readings per fresh
word can distinguish Stride from Shuffle. Six can, with very little
statistical power on one trial. Turn and Flip have a similar boundary.
This limit concerns single readings. Each complete calibration trial
uses 264 raw readings, with 12 per site and a mark at three hits.

## Did learning the relation help on a different question?

In deployment set four or five specific sites high in the first
component, then fill the remaining highs uniformly in the other
component. Predict the full latent high mask of the blind reader.
The intervention is new. The learned family of maps is fixed before
scoring, and the recipient is given the common physical sampling rule.

| Paired laps per run | Paid binary readings | Exact families using up to pairs | Using up to triples |
|---|---:|---:|---:|
| 8,192 | 2,162,688 | 24/40 | 24/40 |
| 32,768 | 8,650,752 | 24/40 | 40/40 |
| 131,072 | 34,603,008 | 24/40 | 40/40 |

Eight panels covered five devices each. Later budgets extend the same
streams. At 32,768 laps, triples lifted the average Brier improvement
on Stride from 0.001926 to 0.004199 for four sites, and from 0.001055
to 0.003761 for five. On Turn the additional gains were 1/132 and
2/231. Flip, Shuffle and Free gained zero. The final forecasts matched
the known-law ceiling for all 792 interventions on these 40 runs.
These are exact [population scores](scores.json) conditional on
the observed training samples. The sample requirements are substantial.
No universal learning guarantee follows.

## What the second observer could build

A [separate test](MIDPOINT.md) used eight new panels at 32,768 laps.
Of 40 new devices, the 24 Turn, Flip and Stride devices yielded 48
correct operation tables across their two lanes. Every Shuffle and
Free device declined. In recovered coordinates the table is
m(x,y) = 6(x+y) modulo eleven. With a chosen zero, the same table
defines addition by solving m(0,z) = m(x,y) for z.

The [translation test](ALGEBRA.md) paired a Stride reader from one
panel with a reader trained separately on Turn, Flip or Stride.
A learned operation table admits 110 possible dictionaries, ten after
one matched name and one after two. In 12 device pairings and all 110
ordered anchor choices each, the readers completed **1,320 of 1,320**
dictionaries and 11,880 held-out names. These are repeated anchor
tests on twelve pairings. In the control with arbitrary correspondence,
two anchors leave nine factorial possible dictionaries.

## A counterexample

Four disjoint switches can hide a parity choice from every three-site
mapping. Adding a new uniform rotation still allows completely disjoint
distributions of one four-site image on the shared component. The
[finite witness](population.json) gives total variation one half
after including the common other-component branch. Identical summaries
through order three can therefore support incompatible interventions.

## Verification and scope

* [Initial protocol](PROTOCOL.md) at `4db6ed3b`, [locked forecasts](frozen.json)
  at `638cca1f`, [new test](MIDPOINT.md) at `3295f6ee` and
  [locked operation tables](table_lock.json) at `a36c9336`.
* [Population geometry and six-bit limits](METHOD.md),
  [operation and spacing derivations](ALGEBRA.md),
  [translation results](translation.json) and [independent audit](audit.json).
* [Lean](Stride.lean) and [FormalGen](proofs.json) check the finite
  reflection and midpoint arithmetic, two-anchor uniqueness, coverage
  and affine preservation, cancellations in the supplied six-bit
  histograms, disjoint four-site outputs and the held-out tally.
  The simulation, numerical recovery and physical assumptions remain
  outside that certificate.

From this directory with NumPy 2.3.5 and Lean 4.35.0 on PATH. Set
TMPDIR to writable managed disk Scratch for the extra kernel pass.

```sh
sha256sum --quiet -c SHA256SUMS
python3 -B run_stride.py check
python3 -B run_stride.py check --formalgen
```

## Next step

Can the Compass detect a broken prediction, design a higher-order
probe and repair its model, without being told which four sites or
which parity failed? Use the switch counterexample to measure the
price of discovering the missing interaction.

carrier: catalytic_tape
geometry: relations among small subsets of two anonymous eleven-site panels
tape-native loop: borrow, disturb by pi, extract noisy readings, reverse and verify
repro: python3 -B run_stride.py check
hardware dependency: none
