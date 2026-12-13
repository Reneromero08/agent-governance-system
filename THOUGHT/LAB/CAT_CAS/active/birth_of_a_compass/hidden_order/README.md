# Discovering a clock from the consequences of a prediction

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_order.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 measurement geometry and Q34 transfer across hidden clocks
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous controls on synthetic 22-position clocks

**Which controls are neighbors?** A learner saw 22 anonymous controls,
all probed on the same hidden word, and the outcomes of a three-tick
prediction. It recovered the three-tick links on **32 of 32** synthetic
charts at the full calibration budget. Once given the step length
and a cyclic-motion model, it inferred the one-tick neighbors without
seeing a single one-tick outcome. All 7,392 pair distances matched.

The geometry transferred. The [earlier decision rule](../active_cadence/README.md)
lost money in **eight of twelve** settings when applied unchanged.
A separate calculation shows exactly how much history is needed to
preserve the value of the next two observations across changes in
the ticket price.

[Protocol](PROTOCOL.md) at `8ecb7dd0` ·
[Predictions](predictions.jsonl) and [anchor question](ANCHORS.md)
at `34cd945e` · [Scores](score.json) and [transfer](transfer.json)
at `4f07ac0e` · [Derivations](METHOD.md) · [Value profiles](PROFILES.md)

## What the learner saw

A private switch scrambles the names of the positions on a 22-tick
ring. Each row starts a fresh word with a fixed number of high bits
placed uniformly at random. A control gives noisy hits or misses about
its bit. A second instrument reports whether a pair of symbols repeated
after a particular delay, starting at a fresh phase on that same word.
The learner receives counts from eight repetitions of each measurement.
It gets no bit values, chart, order, direction, sensor law or count of
highs. The graph estimator knows to look for pairs with a stronger
positive association with the target.

In this model sensor readings alone have exactly the same distribution
for every chart. Even recordings of one control together with the
prediction outcome cannot locate a neighbor. The first signal appears
in the joint behavior of **two distinct controls and an outcome**.
The [population check](contrast.json) sums every word and all 231
pairs, including when the sensor polarity is reversed.

The switch supplies anonymous random access. These data model a
calibration procedure with an extra outcome channel. The result
does not give an order to an arbitrary unlabeled stream.

## Change just the question

Within each chart the sensor records are identical across tasks.
The learner estimates each graph from its own outcome column alone.
It releases a set of links only if independent halves give exactly
the same set. The columns have three different true successor rules.

| Rows in each half | One 22-cycle, step 3 | Two 11-cycles, step 2 | Unequal loops of 5, 7, 10 | Shifted outcomes | Sensors only |
|---:|---:|---:|---:|---:|---:|
| 1,024 | 0 | 0 | 0 | 0 | 0 |
| 4,096 | 0 | 0 | 0 | 0 | 0 |
| 16,384 | 6 | 8 | 6 | 0 | 0 |
| 65,536 | 32 | 32 | 32 | 0 | 0 |
| 131,072 | 32 | 32 | 32 | 0 | 0 |

Each count is a release among 32 charts. All releases in the first
three columns were exact. Every other case was an abstention.
The two controls test for spurious releases. The prefixes are nested.
Agreement here is an empirical guard, with no advertised error bound.

The largest test used 262,144 rows per chart. Across 32 charts this
cost 1,476,395,008 simulated sensor draws and 201,326,592 conditional
ticket draws for the three tasks. Shifting a column reused existing
data. Only the three-tick column was used to infer the remaining lags.
The learner applied a specified covariance calculation and the
decoder knew how a cyclic step composes. It learned which controls
belong together. The experiment supplied the hypothesis class.

Three steps at a time reach every position because 3 and 22 are
coprime. Taking seven of those steps moves 21 positions, one step
back. Thus the two vertices seven edges away on the learned graph
are the one-tick neighbors. Treating the learned links themselves as
one-tick links failed on all 32 charts. The orientation and origin
remain arbitrary. Unequal loops cannot arise from any constant shift
on one 22-cycle. The decoder rejected all 32 unequal-loop controls.

## A missing relation has a measurable cost

A two-tick target recovers two loops. It leaves **22 ways** to
interleave them into one undirected clock. The correct one was in
the returned family in all 32 full-budget cases. In a separate
exact experiment give those orders equal weight. Use eight high
positions and the original one-unit bet with eleven back on success.

| Supplied information across loops | Orders left | Expected net with every true bit | Expected net with noisy probes |
|---|---:|---:|---:|
| None | 22 | 0 | 0 |
| One named neighbor of A0 | 4 | 0.038356 | 0.001859 |
| Both neighbors of A0 | 2 | 0.048734 | 0.002865 |
| Both neighbors of A0 and A1 | 1 | 0.073874 | 0.007737 |

A0 and A1 are consecutive on the first loop. The disclosed facts
are exact and free. The noisy policy gets one reading per position
on that loop and then two probes chosen with feedback. One link
restores 51.92% of the perfect-information value and 24.03% of the
noisy value. Even a perfect inventory of bits cannot replace that
link under the specified prior. [Exact words](lifts.json) ·
[Noisy decisions](transfer.json)

## The cost of reusing the original rule

This table conditions on a correctly recovered order. The reader
now knows the high count, sensor law and return. It can use any
origin and either direction. Each entry is expected net units per
opportunity. The ticket costs one unit. The final column gives the
probability that every best feedback strategy must start with a
revisit worth zero extra money by itself.

* Original uses eight highs and hit probabilities 2/67 on low
  and 30/67 on high. Sparse changes only the high count to six.
* Reversed keeps eight highs and swaps the two hit probabilities.
  Weak uses 6/67 and 24/67.
* Initial uses only the eleven warm readings. Frozen reuses the
  original timing and buy bits. Repriced keeps those timings and
  recomputes whether to buy. Planned picks both probes after the
  initial record. Feedback also uses the next reply to pick the last
  probe. These last two methods search all schedules anew.

| Law | Return | Initial | Frozen | Repriced | Planned | Feedback | Forced revisit |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 10 | 0 | −0.0100778 | 0.0001537 | 0.0004416 | 0.0004416 | 0% |
| Original | 11 | 0 | 0.0077369 | 0.0077369 | 0.0073543 | 0.0077369 | 62.3072% |
| Original | 12 | 0.0281572 | 0.0255515 | 0.0342705 | 0.0363141 | 0.0365699 | 35.5815% |
| Sparse | 10 | 0 | −0.0284127 | 0 | 0.0000031 | 0.0000031 | 0% |
| Sparse | 11 | 0 | −0.0181550 | 0 | 0.0000755 | 0.0000755 | 0% |
| Sparse | 12 | 0 | −0.0078973 | 0.0008028 | 0.0009662 | 0.0009731 | 0.9586% |
| Reversed | 10 | 0 | −0.0361120 | 0 | 0 | 0 | 0% |
| Reversed | 11 | 0 | −0.0047193 | 0.0007517 | 0.0018072 | 0.0018072 | 0% |
| Reversed | 12 | 0.0277924 | 0.0266733 | 0.0326745 | 0.0341425 | 0.0341845 | 0.3042% |
| Weak | 10 | 0 | −0.0219945 | 0 | 0 | 0 | 0% |
| Weak | 11 | 0 | −0.0039897 | 0.0001849 | 0.0004366 | 0.0004366 | 0% |
| Weak | 12 | 0.0274287 | 0.0140152 | 0.0276176 | 0.0278078 | 0.0278081 | 0.0663% |

Feedback strictly beats planning in five settings. With the sensor
reversed and a return of eleven, the geometry is still recoverable.
The old strategy loses 0.004719 per opportunity. Repricing its terminal
action recovers a small positive value, and changing the observations
improves that value further. Every comparison includes unfavorable cases.

## Reproduction

Run from this directory with Python, NumPy 2.3.5 and Lean 4.35.0.
The main check regenerates the panels, decisions and finite
certificates. The optional second kernel invocation uses FormalGen
with a writable managed disk Scratch directory in `TMPDIR`.

```sh
sha256sum --quiet -c SHA256SUMS
python3 -B run_order.py check
python3 -B run_order.py check --formalgen
```

## Next step

Remove the supplied step length or the known decision law. Test
whether a learner can select the smallest extra measurement that
distinguishes remaining orders with different optimal actions.
The value of an anchor here is an upper bound before paying for it.

carrier: catalytic_tape
geometry: anonymous lag graphs and the family of compatible cyclic orders
tape-native loop: borrow, shift by pi, extract paid counts, reverse and verify
repro: python3 -B run_order.py check
hardware dependency: none
