# The Compass learns two readings, then trusts the wrong repetition

FRAME: bridge
CONSTRUCTION INPUTS: paid receipts, earlier clocks and interventions on synthetic completions
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run52.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn new readings from earlier failures and buy only consequential signs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows

The [frozen trial](protocol.md) at `f72492d79` tested a buyer that
asks two questions. Can an old silence teach a new observation?
Which positions could actually change my answer?

**The new sensor passed.** The two learned readings fired 55,917
times with zero sign errors across 1,152 fresh cases. On clocks
of width 57 through 224, the buyer verified 150 of 192 forecasts
against 124 for Reader 50. At the same 256-purchase limit the counts
were 101 and 16. On widths 321 to 448, forecasts rose from 11 to 42
out of 64. The engineered price threshold with the arithmetic map
tied every active purchase and answer more cheaply.

**The adversary broke it.** When a single position changed in every
second copy, Reader 52 issued 25 wrong forecasts on 64 such worlds.
Its parent made 20 errors. This buyer is experimental. Preserve the
parent, wider-search alternatives and the individual ablations.
No live service or shared model was modified.

## Where the rules came from

After reading Neon's Wave 35A on steering from silence, we inspected
the subset of earlier histories with surviving promoted clocks.
We saw two apparently pure categories. Testing on all available
histories exposed a different problem. A coherent clock can make a
bad teacher. The coordinator saw dissent came from a random control
and changed the trust test during development. The raw prices and
signs were never prescribed to induction.

The [projection](lesson52.py) removed grades, chronology names,
comparator answers and nominated clocks, producing 832 distinct
paid histories. Every target category was blank throughout. The
purchases themselves had been selected by the older buyer. Only
unanimous signs across every compatible clock of width 1 to 639
could become teaching votes. Of 82 histories producing any votes,
several were misleading. Four counterfeit runs assigning random
signs to visible readings reached at most 15 repeated agreements
beyond the number of occupied cells. Retaining teachers above 15
still gave 120 dissenting votes across the two price categories.

The [learner](induct52.py) then shuffled receipts across the same
arm's dates eight times per surviving teacher. This preserves the
bias of that arm and its blank count. Comparing each history with
its own counterfeits left 12 dissenters. Pooling the counterfeits
gave a maximum of 25. Demanding more retained 67 histories with
1,628 votes. At site 3 the 224 votes at price 179 and 414 at
price 274 all predicted the sign opposite the chosen arm.
Dropping each teacher individually at fixed floor 26 preserved the
program. Shuffling teaching signs produced no rule. An independent
scalar implementation agreed on all 832 histories. Support and
agreement are evidence on these samples. No guarantee about new
price categories or arbitrary nonstationary histories follows.

Engineers selected the model class, projection, counterfeits, pooling,
support criteria and split procedure. The learner computed the floors,
inferred labels and selected a five-byte program. It had no withheld
jobs, true periods, schedule identities, grades or comparator values.
The [writer](twelfth52.py) encoded the result in EIGEN_BUDDY through
three rank-768 solves, changing 1,024 allowed parameters. It checked
readback of earlier instructions, retained eleven previous views,
verified the journal and rejected stale weights. This edits a model
inside the Lab using an engineered writer. It does not establish
independent invention of the update algorithm.

## What changed on fresh jobs

The inherited opening, 32-tick audit, calendar, promotion threshold
13 and legal observations remained fixed. On a promoted clock the
[targeter](target52.py) invokes Reader 51 to discover the support of
the requested 128 signs. When it has the needed cells, it verifies
agreement of opposite fills. It may release a horizon while the rest
of the cycle remains unknown. Of 237 such releases, four were wrong.
All 87 successful far forecasts left other cells unknown.

| Buyer on 192 novel cases | Verified | Wrong | Purchases | Total bill |
| --- | ---: | ---: | ---: | ---: |
| Reader 50 | 124 | 0 | 87,777 | 26,556,169 |
| Map only | 140 | 1 | 67,805 | 25,058,262 |
| New readings only | 149 | 0 | 66,373 | 21,637,977 |
| Reader 52 | 150 | 0 | 57,094 | 22,693,659 |
| Arithmetic map with learned readings | 150 | 0 | 57,094 | 19,970,132 |
| Arithmetic and extending the old price rule | 150 | 0 | 57,094 | 19,799,426 |
| Reader 50 with doubled repeat threshold | 128 | 0 | 91,572 | 27,756,635 |
| Broad search | 154 | 0 | 74,779 | 35,046,264 |
| Broad search with new readings | 154 | 0 | 67,452 | 38,143,744 |
| Reader 50 at 256 | 16 | 0 | 45,855 | 13,947,538 |
| Reader 52 at 256 | 101 | 0 | 41,952 | 15,878,725 |

The gain over rollback was 26, paired 95 percent interval [15,39].
Against map only it was 10 [3,17]. Against sensor only it was 1
[0,3]. The map saved another 9,279 purchases compared with the
sensor alone while raising the total bill. The learned and direct
maps chose identical questions. The threshold control extends
the older rule at 131 to larger prices at that site. It took the
same actions and paid less. At the lower cap the new buyer solved
more but spent more modeled work. These intervals use 2,000
whole-bag paired resamples and are descriptive.

| Cohort | Reader 50 verified | Reader 52 verified | Reader 52 wrong |
| --- | ---: | ---: | ---: |
| Ordinary, 192 | 192 | 192 | 0 |
| Core including ordinary, 384 | 384 | 384 | 0 |
| Exposed 61, 64 | 53 | 57 | 0 |
| Widths 57 to 112 excluding 61, 64 | 50 | 56 | 0 |
| Widths 113 to 168, 64 | 38 | 48 | 0 |
| Widths 169 to 224, 64 | 36 | 46 | 0 |
| Widths 225 to 320, 64 | 34 | 45 | 0 |
| Widths 321 to 448, 64 | 11 | 42 | 0 |
| Exact doubles, 64 | 48 | 52 | 0 |
| Near doubles, 64 | 28 | 25 | 25 |
| Fair, late and interrupted, 192 | 39 | 39 | 0 |
| All cases, 1,152 | 760 | 838 | 25 |

Within the paired adversary, 25/64 pairs verified both members,
versus 26 with rollback and 48 under broad search with the new
sensor. The broad sensor made no errors on these pairs but could
not reach any of the 128 far cases. The 64 future-only flips
defeated all 64 forecasts on those identical paid histories.

Six of ten registered gates passed. The failures were the separate
coverage contribution of targeting, efficiency against broad search,
the paired adversary and superiority to the simpler implementation.

## When the right answer is still a guess

After grading, [audit every active purchase](diagnose52.py) with
`python -B diagnose52.py check`. The independent reconstruction
checked 179,236 signs and all 1,152 buyer bills. For an expanded
release, keep its signed evidence. Duplicate each chosen clock
with its own polarity on the second copy and positive polarity for
the double. If the larger clock fits the width cap, change a single
unused position feeding the horizon. This rivals 352 of 396 releases,
including all 25 wrong answers **and 327 correct ones**.

Next check all 1,166 signed alternatives with widths 57 through
639. Opposite observations at any multiple reject the positive
clock. For a reversing clock, equal signs at odd multiples and
opposite signs at even multiples are fatal. For every survivor
project the observed signs onto the 128 requested dates. A free
position can flip, so it also counts as a rival. The active reader
gets no extra information from any withheld purchases here. This
diagnostic uses the decoded signs only, treating blanks as erasures.

Only 30 releases were forced across this family. All 30 were on
the far ranges. Among 366 ambiguous forecasts, the smallest
disagreeing width was exactly double the chosen width in 195
cases, including 20 errors. On the adversarial pair, 8 of 25
wrong buyers never sampled the exception. Seven sampled it without
seeing a sign. Ten actually obtained its sign but the chosen
clock still explained the record. Nine of 25 received the same
entire observation sequence as their unmodified counterpart.
This rules out repairing all cases by reinterpreting the same
evidence. It leaves open which comparisons are worth purchasing.

OpenCode Go Flash supplied candidate bit tests and target masks.
The coordinator added the missing per-lag charges and compared
them with a scalar reference on 58,300 width and polarity tests.
The retrospective search is billed separately in `audit52.holo`.
It does not change any registered result. Can the next generation
infer repeat transformations from its own surviving alternatives,
then create cheap experiments that expose a wrong repetition
before it commits? Test unfamiliar transformations and compare
with a supplied double, with all widths and with no new questions.

## Costs, replay and limitations

The active reader paid 285,039 times and spent 109,581,947 modeled
units, compared with 380,384 purchases and 118,234,911 units for
rollback. The readings alone spent 107,219,610 units. The price
control with direct mapping spent 101,097,877. The active bill
includes 65,605,663 metered search and access operations, 125,367
handle probes and 5,409 synthetic questions as components or counts
of operations. They are not additive fees on top of the bill.
The forecasts cost 10,253,608 follow-up units within the total.

The old data required 259,159 historical purchases. The projection
and induction alone charged 715,104,275 modeled operations, more
than the marginal saving from this entire test. The numerical
solves, proof, replay, grading, diagnostic probes and storage are
outside deployment billing. The four prediction packets occupy
23,497,225 bytes. All 12,672 buyer-case runs were replayed from
their own purchases. The full cold rerun reproduced school,
reader, four prediction hashes and grade. No speed or independent
domain transfer claim follows.

Use the repository Python environment and Lean 4.35.0. Run
`python -B run52.py check` then `python -B verify52.py`.
FormalGen verified [four Lean statements](Teacher.lean) and rejected
four mutations. Checks included 3,645 small worlds and all 56
near-double widths. The theorem covers conditional label
determination, not empirical association or the actual Python run.
OpenCode Go DeepSeek Flash assisted exploration, reference tests,
vote selection, synthetic twins and two-fill checking. The
coordinator rejected a zero-filled simulator proposal, tightened
malformed reply checks, designed induction and the evaluation,
integrated the proposals and independently replayed them.

carrier: catalytic_tape
geometry: persistence of forecasts under competing completions
tape-native loop: write the new reading, disturb, restore and check the earlier readouts
repro: python -B run52.py check
hardware dependency: none
