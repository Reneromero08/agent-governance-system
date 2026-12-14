# Does the model of comparison value transfer?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn what makes a partial search informative and use that model to change the search order
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite search orders in a binary measurement language

**The learned order found 129 of 192 hard minima. Its parent
found 60 and a shuffled search found 127.** The new order beat
the parent in both cohorts. There is no clear advantage over
shuffling. The [mechanism](MECHANISM.md) learned to count distinct
candidate solutions on tiny self-generated examples. The main
remaining limitation is deciding which placements to prioritize
when the same physical problem is encoded in another order.

The [protocol](PROTOCOL.md) is at 8add52d3. The neural [program](order.holo)
and generators were frozen at e81b403b. [First](answers0.holo) and
[second](answers1.holo) cohorts were committed at 8ec38504 before
opening the combined answer audit. Each used a separate cold
reader. No old failure, test answer, graph endpoint or hidden
generator bound was given to the ordering mechanism. All arms
saw the same anonymous banks, 65,536 candidate visits and 4,096
extra records per request. The [primary results](results.json)
count every designated case, including fallbacks and refusals.

## Registered comparisons

| Hard cases | Parent | Learned | Fixed | Shuffled | Reversed probes |
| --- | ---: | ---: | ---: | ---: | ---: |
| First 96 | 42 | 81 | 68 | 80 | 72 |
| Second 96 | 18 | 48 | 48 | 47 | 42 |
| Binary, 128 | 32 | 82 | 75 | 77 | 72 |
| Cubic networks, 64 | 28 | 47 | 41 | 50 | 42 |
| Total, 192 | 60 | 129 | 116 | 127 | 114 |

The first two and next two rows are separate partitions of the
same tests. Each binary problem had a hidden construction of size
five. Each graph was generated independently and had a request
at distance five. The independent audit found minimum five in
all 192. This deliberate conditioning cannot estimate performance
on unselected problems. Thirteen graph requests were certified
by the shared earlier steps. On the other 179, all orders ran
the same complete layers through cost four and spent the balance
on a single incomplete scan. Failure kept the original sensor.

| Comparison | New wins | Lost wins | Gain in percentage points | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Parent | 80 | 11 | 35.94 | 27.60 to 44.27 |
| Best fixed training program | 26 | 13 | 6.77 | 0.52 to 13.02 |
| Shuffled | 35 | 33 | 1.04 | −7.29 to 9.38 |
| Reverse probe order | 51 | 36 | 7.81 | −1.56 to 17.19 |

Each interval uses 10,000 seeded paired resamples. The comparisons
are descriptive and unadjusted for multiplicity. The registered
gain against the parent passed. The stronger requirement to beat
the parent and the shuffle failed. No guaranteed earlier solution
was lost. All eleven primary losses were previous partial successes.

| Arm | Solved | Visits | Paid taps with fallback |
| --- | ---: | ---: | ---: |
| Parent | 60 | 11,144,213 | 3,633 |
| Learned | 129 | 9,215,331 | 2,351 |
| Fixed | 116 | 9,835,818 | 2,559 |
| Shuffled | 127 | 9,456,829 | 2,390 |
| Reverse probes | 114 | 9,769,244 | 2,537 |
| Change index order only | 67 | 11,027,762 | 3,519 |
| Change probe order only | 106 | 9,779,190 | 2,812 |

All seven peaked at 4,096 records. The starting sensors used
4,484 taps and the sum of exact minima was 960. The new order
only affected the final layer. In the smaller cohort, changing
the probe order alone certified 86, ahead of the learned 81.
In the larger cohort it fell to 20 against 48. The two branches
coincide with the two width strata, so this cannot separate the
effect of branch choice from scaling without further interventions.

## A regression from moving the same inputs

I moved the five hidden construction taps to the front or back
of each of 24 fresh banks. Within each pair the measurements
and target were identical up to reindexing. Eight early encodings
were already solved by the common prefix.

| Encoding of the same 24 banks | Parent | Learned | Shuffled |
| --- | ---: | ---: | ---: |
| Early | 24 | 8 | 18 |
| Late | 0 | 12 | 14 |
| Both encodings solved | 0 | 4 | 12 |

The inherited order was strongly biased toward early solutions.
The update moved that bias and solved both versions in just four
pairs. It is unsuitable as an unconditional replacement. Each
arm solved the 16 short, eight low-rank and eight low-nullity
controls. None solved any of the 16 cost-six controls. Across all
288 requests the learned rule scored 181 against 116 for the
parent and 191 for the shuffle. This aggregate includes correlated
placements and is outside the primary statistic.

## What sharing a budget can and cannot recover

The [post-score diagnostic](split_bound.py) uses the recorded
first hit of each independent search. Both learned and shuffled
orders solved 94 primary cases. Thirty-five were unique to the
learned search and 33 unique to the shuffle. A chooser told
which would win could therefore get 162. That label is unavailable.
Splitting visits equally after the common prefix got 124.
The best single interruption time selected in hindsight gave
132. The best separate times selected in hindsight at 34 different
widths gave 152. These last two figures maximize over the scored
cases. They are optimistic comparisons for a restricted schedule,
not results for a trained controller.

The [calculation](split.json) treats each switch as a new load
and charges both index builds. Give the learned order up to t
visits after the common prefix and the shuffle what is left.
For a learned first hit at b visits the cut must be at least b.
For a shuffled first hit with a visits to spare it must be at most
a. Sweeping these endpoints checks every integer cut. It assumes
no state reuse between orders and no extra observations before
the switch.

## Evidence and next question

The [auditor](independent_scan.py) verified every claimed minimum
using the original binary coordinates, graph distances and
independent optimization. It checked 6,217,610 subset visits for
the bounded reference problems and rejected 18 corrupted claims.
No false minimum was found. The packets preserve 32,235 responses
and 15,029 silent generators. Borrowed bytes returned to matching
SHA-256 digests. A separate native reconstruction and both cold
transfers reproduced the frozen bytes. The inherited reader
remains addressable for rollback and reproduced its previous
development solutions, late match and tiny calibration checks.

The seven independent bills sum to 97,178,390 visits across all
288 requests. Shared prefixes, duplicate orders and the extra
independent parent replay used 67,440,240 actual candidate visits.
The comparison excludes prior fitting, the immutable input,
arithmetic within one visit and Python allocation costs. The
native edit used 58.83 user CPU seconds. The original transfers
used 136.38 and 144.01 user CPU seconds with peak process RSS
940,544 and 940,396 KiB. Replay with the Lab Python environment,
NetworkX 3.6.1 and Lean 4.35.0 using [run.py](run.py). Formal
conditions, training costs and their boundaries are recorded
in [the mechanism note](MECHANISM.md).

Keep both readers and the shuffled control. A prospective test
should ask whether the Compass can recognize when its own
placement model fails on a changing source, then learn how to
test an alternative without being told the new ordering. Use
fresh worlds, no scored labels, charged diagnostics, equal
budgets and an explicit limit for indistinguishable histories.

carrier: catalytic_tape
geometry: unresolved response families and redundant decompositions of each candidate measurement
tape-native loop: carry the uncollapsed response family and write policy through borrowed bytes, reverse and check the digest
repro: python -B run.py check
hardware dependency: none
