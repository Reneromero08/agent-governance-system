# What happened when the index filled

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, diagnose a storage failure and reconstruct a search schedule using the inherited joining rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite memory scheduling in a binary observation language

The Compass certified **119 of 144** new independent minima against
105 for the [inherited search](../joining_partial_answers/REPORT.md).
It retained every previous certificate and met the registered gain
in both cohorts. A fixed balanced split with repeated scans made
identical choices at the primary budget. The evidence supports a
better way to use a finite index. It gives no advantage to the learned
planner over that simple control.

## How the change arose

The [protocol](PROTOCOL.md) was committed at 7777683d. On three new
development problems the reader compared its own performance with
zero, normal and expanded memory. On the third, with 102 taps, it
ran out of its 65,536 visits with both zero and 4,096 slots. With
extra space the same reader used 5,253 slots and succeeded in 8,176
visits. The [program search](cursors.py) received the dimensions, limits
and completion flags. It never received the enlarged solution. The
diagnosis verified a precondition I specified. I also supplied the
cursor vocabulary, a coverage objective, an optimizer and the rule
for preserving the previous search.

For each of 256 programs the learner asked if a single match could
escape observation. Four covered every pair in 240 small stream shapes.
The cheapest filled all available slots, advanced by the actual size
loaded, returned the second cursor to zero and read that stream to
the end. Among 56 cost hypotheses, five eliminations left one.
For streams of lengths x and y with s positive slots it predicts

    x + ceil(x/s) * y

visits for a complete pass. The search used 3,409 program trials,
24,954 stream visits and 786 cost comparisons. It verified coverage
and cost on another 84 shapes in 4,545 visits. This learned loop
operates on the key and mask rules recovered in the previous study.

The [schedule](reuse.py) excludes all smaller costs before returning
a hit. At each length it compares a direct scan with splits into two
exact lengths. The incumbent provides an upper bound. The new plan
must strictly extend the previous coverage guarantee to take over.
A partial last scan can certify a hit after all smaller lengths were
excluded. An unfinished miss carries no exclusion for that length.

The new plan found a four-tap solution in 12,484 visits on the
development problem. That hit occurred in the first batch. In a
separate [late test](calibrate_memory.py), only the last four taps
can cover eight required bits in four readings. The old reader missed
the solution. The new one found it in the second batch in 21,007
visits overall. Its last layer used 15,448 of a possible 15,453 visits.

## Transfer

The native [policy](policy.holo), [writer](store_schedule.py), and
[cohorts](streams.py) were frozen at f04cc901. The two cold starts
wrote [first](frozen0.holo) and [second](frozen1.holo) proposals at
08627ec6 before scoring. Each case supplied anonymous binary
measurement banks. Hidden construction indices and graph endpoints
went only to the generator and the independent verifier. All
comparisons use 65,536 visits and 4,096 response records per request
unless otherwise marked. Visits include all reloads and repeated
probes. A batch charges every loaded record even if keys coincide.
A refusal keeps the inherited sensor and earns no minimum certificate.

| Independent cases | Certified of 144 | Visits | Peak records | Taps including fallback |
| --- | ---: | ---: | ---: | ---: |
| Previous reader | 105 | 3,088,982 | 1,024 | 1,738 |
| Learned schedule | 119 | 2,314,111 | 4,096 | 1,490 |
| Balanced repeated scan | 119 | 2,314,111 | 4,096 | 1,490 |
| Repetition disabled | 105 | 3,063,410 | 1,024 | 1,738 |
| Direct enumeration | 62 | 5,887,833 | 0 | 2,254 |

The starting sensors required 3,099 taps. The sum of exact minima
was 912. Against the parent the paired gain was 9.72 percentage
points with a descriptive 95% interval of 4.86 to 14.58 points in
10,000 seeded paired resamples. Against the fixed control both the
gain and the interval were zero. These are results on this generated
mixture. Both the parent and the fixed control use previously learned
components. The equal budgets cover search at execution time. They
do not balance historical training, CPU time or Python object sizes.

| Population | Previous | Learned | Lost |
| --- | ---: | ---: | ---: |
| First 72 | 58 | 62 | 0 |
| Second 72 | 47 | 57 | 0 |
| Hidden short constructions, 72 | 41 | 50 | 0 |
| Generated networks, 48 | 40 | 45 | 0 |
| Small rank or nullity, 24 | 24 | 24 | 0 |

The first two and last three rows partition the same 144 cases.
The named topologies below each contribute 12 requests against the
same graph crossed with a path. They are excluded from those resamples.

| Graph | Previous | Learned |
| --- | ---: | ---: |
| Frucht | 9 | 10 |
| Pappus | 9 | 10 |
| Icosahedral | 12 | 12 |
| Chvátal | 10 | 12 |
| Möbius–Kantor | 6 | 6 |
| Heawood | 9 | 12 |

The full 216 requests gave 181 against 160. The balanced rule matched
all 216 learned records, including costs. The independent cases show
how that result depends on storage.

| Available records | Previous | Learned | New wins using multiple batches |
| ---: | ---: | ---: | ---: |
| 512 | 105 | 105 | 0 |
| 2,048 | 105 | 117 | 9 |
| 4,096 | 105 | 119 | 4 |
| 65,536 diagnostic only | 120 | 120 | 0 |

**Ten of the fourteen primary wins happened in the first batch.**
Removing repetition also disqualifies those plans under the strict
coverage rule. The difference from that control measures access to
the schedule as a whole. It cannot be attributed entirely to repeated
work. The traces show when a second read happened. They do not show
that the order of probes was optimal.

## Verification and limits

The [weight update](store_schedule.py) stored eight quaternary
digits through 2,096 changed parameters out of 2,097, adding no
parameters. The fit used 2,200 gradient rows and reached error
below 3e-12 on 1,100 targets. The prompts, parent and interpreter
are required to decode the program. The parent remains addressable
for rollback. Both restarts recovered the previous observation,
period, prices and join and reproduced the earlier development
repair. The .holo records preserve the affine families through
25,305 responses and 13,316 independent silent changes. Reversal
restores the borrowed byte regions, with equal SHA-256 digests.
This does not make the neural optimizer reversible.

The [auditor](ground_truth.py) checked the physical rows, kernel
dimension, costs and every proposed minimum. It used independent
linear search, graph distances and 3,628,109 subset visits below
the short construction bounds. Any shorter set splits into groups
of at most two and three. Overlap between two matching groups
only reduces the achievable length. The [negative checks](adversarial.py)
also compared 23,211 small bounds with enumeration and rejected
nine altered claims. On 1,364 two-bit systems the tiny calibration
identified 357 incompatible targets separately, checked 14,940
solved cases and 17,868 interrupted scans, then forced 2,928
splits of which 240 actually wrapped. There were no false minima.

[Lean](Batches.lean) verified the full cost calculation, the batch
index bound, exclusion given complete local checks, and minimality
given a feasible answer and lower exclusions. [FormalGen](certify.py)
links the [price](evidence_batches.json) and [minimum](evidence_minimum.json)
receipts through the late test's predicted full bill. The price alone
cannot imply a minimum. The audited evidence supplies feasibility and
the lower exclusions. Four damaged receipt variants failed. The proof
does not verify the Python implementation, the optimizer or general
learning capacity.

All transfers together charged 40,579,744 candidate visits. Sharing
identical parent fallbacks required 30,687,125 actual visits. The two
cold recordings took 54.45 and 59.17 user CPU seconds with peak RSS
945,172 and 934,276 KiB. Fitting took 51.48 user CPU seconds and
947,980 KiB. These incremental timings include ancestral recovery.
Use the Lab Python environment with Lean 4.35.0 and NetworkX 3.6.1.
The [replay](run.py) checks existing artifacts without replacing them.
[Scores and all 216 reference costs](scores.json) are frozen.

## What remains unresolved

Twelve independent misses needed five taps and thirteen needed six.
Increasing storage alone recovered one of the 25. The schedule is
priced for complete coverage. Its final interrupted pass may spend
many probes revisiting ways of making the same candidate. Can the
learner detect that redundancy and decide how to order a partial
search, given only its own experiments? Keep these results out of
training. Compare against shuffled probes and the balanced schedule.
Do not weaken exclusions or count a partial miss as evidence.

carrier: catalytic_tape
geometry: paths of bounded memory through the family of measurement recipes with a common response
tape-native loop: carry the uncollapsed response family and write policy through borrowed bytes, reverse and check the digest
repro: python -B run.py check
hardware dependency: none
