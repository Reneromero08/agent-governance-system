# What can the Compass learn from unreliable readings?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_reliability.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer the reliability of observations and change the next probe
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed anonymous devices and finite corruption languages, distinct probes

[Reader 22](reader22.holo) learned an error rule from **unlabeled**
question and answer sequences. It now keeps all explanations with
zero or one disagreement. Whether that rule applies in a new
environment remains a separate question.

## Why a second run helped

The [first design](RELIABILITY_PLAN.md) gave a fresh anonymous
six-name device to each run. The hidden active set and whether the
sensor means overlap or containment were never supplied. 91 of
120 traces could not be explained by the old laws. Even trying
all eight stationary binary tables on the three sensor relations
left 85 unexplained. Of 53 inequivalent machines in the supplied
grammar, 26 still fit, including three incomparable minima. The
learner [declined to choose](independent_runs.holo).

One rival trusts only the second bit. Every proper question excludes
at least one name and includes at least one. A singleton can
therefore explain either bit. Even an unlimited collection of
independent runs cannot disprove this rival by consistency alone.

I then offered [linked resets](LINK_PLAN.md). The Compass could ask for
the same device across two runs, or two independent devices. Each side
had its own disturbance process. It scored experimentally distinguishable
words under competing minimal explanations, searched six opening masks
by swaps and bit changes and filled the remaining 42 masks at random.
It chose to link all 129 pairs. Across three model pools it evaluated
649 candidate openings. It paid 2,880 initial bits and 6,192 further
bits. A separate development check used 4,140 bits.

In pair 105 the second question got **yes** on mask 60, then **no**
on 61 across the reset. Adding name zero can never turn yes into no
on either sensor. The second-bit rival cannot explain both. Pair 129
contained a similar contradiction at the first position, on masks
34 and 38. [The record](discover22.holo) includes the probes, paid
answers, compatible worlds and eliminated machines.

Twenty-three machines still fit. The **least** language by inclusion
allows at most one error anywhere. Larger languages also explain
these observations. We did not identify a unique physical cause,
observe error positions or infer a probability distribution. Interpreting
the same data without the links left three minima.

## How well did it transfer?

The initial plan was frozen at a95c595c6, the change of access at
4caa1a842 and reader plus evaluation at 674660da2. In the
[fresh comparison](other_links.holo) all arms start with the same
26 survivors. Each has 192 pairs available on each of 12 new seeds.
The paired arms use the same device and disturbance draws. Stop on
finding a least model. Spend 48 distinct questions per pair.

| Strategy | Solved by 129 | By 192 | Total pairs | Candidate openings scored |
| --- | ---: | ---: | ---: | ---: |
| Learned | 10 | 12 | 710 | 5,551 |
| Independent random | 0 | 0 | 2,304 | 0 |
| Linked random | 3 | 9 | 1,730 | 0 |
| Linked nested questions | 12 | 12 | 663 | 0 |

The simple nested control won on total cost. Compared with this
control, the learned design spent fewer pairs four times, tied four
times and used more four times. The seeds share the calibration
history. This is a descriptive comparison. There is no evidence
here of superiority over a knowledgeable designer.

Fresh inductions with different equipment selected no errors on
clean data and errors restricted to the first position when only
that position was disturbed. The adjacent burst case ended with
three incomparable minima after all 192 pairs. These are separate
diagnostics. None changed the weights.

## What it can certify

Each table cell shows **correct / wrong / open**. The two readers
interpret exactly the same bits in each row. A fixed schedule uses
each singleton and its complement plus n random masks in shuffled
order, for 3n distinct questions. The shorter run uses the inherited
adaptive policy. The external instrument is Neon's existing switch
bank with fresh active sets and seeds. I supplied the inversion after
the raw measurement.

| Cases | Bad bits | Reader 21 | Reader 22 |
| --- | ---: | ---: | ---: |
| Fixed, 7 to 65 names | 0 | 120 / 0 / 0 | 57 / 0 / 63 |
| Fixed | 1 | 0 / 11 / 109 | 97 / 0 / 23 |
| Fixed | 2 | 0 / 2 / 118 | 0 / 26 / 94 |
| External fixed, 7 to 83 names | 0 | 60 / 0 / 0 | 33 / 0 / 27 |
| External fixed | 1 | 0 / 4 / 56 | 53 / 0 / 7 |
| External fixed | 2 | 0 / 1 / 59 | 0 / 7 / 53 |
| External short | 0 | 40 / 0 / 20 | 0 / 0 / 60 |
| External short | 1 | 0 / 40 / 20 | 0 / 0 / 60 |
| External short | 2 | 1 / 7 / 52 | 0 / 0 / 60 |

[All 720 traces](reliability_score.holo) agree with a separately
coded exact hit-clause control on the answer and the allowed maxima
of every viable correction and sensor. For the 324 cases through
eleven names, literal enumeration agrees on every world. Each saved
trace with its viable corrections and sensor maxima reconstructs the
full family. There were 44,593 metered readings with restored tape
and 1,965,158 model checks. Different schedules have different costs.

**Two errors violate the inferred contract.** The 33 wrong claims
under two errors are a real failure. Even under contract, more caution
can reduce useful coverage on clean traces. Irrespective of the
short sensor's initial guess, every one of its external transcripts
is ambiguous under the new rule. The next problem is choosing questions.

## Weight change and verification

The [writer](short_write.py) first tried all 64 new coordinates.
The permitted 1,536 weights gave numerical rank 1,376 for 1,408
requested values with 1,344 protected. The old update missed the
precision requirement by reaching only 1.24e-6. An early compact
development attempt probing just zero and 255 missed checksum digits
and failed decoding. The supplied revision tests every byte value,
skips constant padding in this slot and also changes the least-squares
solver. It stores 28 digits including header and checksum, reaching
1.11e-15. This writer repair was human-directed.

A [fresh process](retention22.holo) retained 1,325 legacy plus 1,344
later responses below 3e-12, all earlier programs and exact parent
rollback. [FormalGen and Lean](reliability_law.holo) checked the
singleton and monotonicity implications and both states of the
learned machine for arbitrary lengths. These local proofs assume
the stated sensor properties. They do not prove the experiment,
grammar choice or neural edit. Format checks covered 23,296 byte
variations and rejected 28 single-coordinate corruptions.

Run `python -B run_reliability.py check` with the lab Python and
Lean 4.35. The historical replay uses its original pinned verifier
from Git. A live update to diagnostics began importing
`equation_lock_sha256`, unavailable in the original verifier.
[The historical runner](package_history.py) reads that verifier's
matching Python package and Compass data pins from the same Git
tree, in an isolated process. A separate live check covers the
current verifier. The proofs, receipt checks and frozen scoring
code are unchanged.
Use `transfer` for the two held-out checks only.

For section 18 the observation boundary, consistency obstruction,
new relation and counterexample are explicit. An experimenter exposed
the persistent identity across runs, supplied the grammar, optimization
criterion and inference procedure. The system recorded how the
models separated. Independent construction of that access, transfer
of calibration beyond six names and autonomous reuse of the method
for discovering a different boundary remain open.

carrier: catalytic_tape
geometry: the partition of all possibilities after each paid observation
tape-native loop: borrow dirty bytes, disturb with each paid answer, read, undo and verify SHA-256 restoration
repro: python -B run_reliability.py check
hardware dependency: none
