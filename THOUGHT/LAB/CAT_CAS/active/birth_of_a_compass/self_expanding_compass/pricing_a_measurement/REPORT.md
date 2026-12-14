# The reader learned to price two searches. A third beat it.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, model the work of repairing expensive measurements and reuse the model on unfamiliar geometry
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary sensor recipes and software network transfer

The Compass identified unnecessary taps on 1,938 of 5,917 small
systems. It inferred how many candidates two search procedures
would examine and encoded the formulas in its inherited weights.
On 374 new requests it made 246 certified minimum-cost replacements
or confirmations. A simple search in order of increasing recipe
length certified **322**. Both complete methods in the learner's
language were too expensive on the two largest networks.

## What counted as the same measurement?

An existing sensor uses a subset of taps. Take the XOR of those
taps' raw measurement rows. Two such sums have the same meaning
on pairs with matching detectors exactly when their difference
is in the detector row span. Test a tap on a basis of differences
invisible to the detectors. That gives a binary response signature.
The reader seeks the shortest subset adding to the signature of
its own previous sensor. No logical outcome is needed.

The smallest joint failure of the old basis and the raw bit
objective used two bits x and y. The detector reports x. The
taps report x and x XOR y. Reconstructing y uses both taps.
The second tap alone tells whether y differs between any two
records that agree on x. The distinction is preserved, even
though the raw bit being read changed.

The [exhaustive diagnosis](diagnose.py) used every permitted
one-to-three-bit subspace and every ordered invertible tap basis.
Direct enumeration of equal-detector changes gave these totals.

| Measurement choice | Taps across 5,917 systems |
| --- | ---: |
| Inherited sensor | 10,129 |
| Cheapest member of its offered basis | 9,305 |
| Best among globally sparsest raw rows | 9,377 |
| Minimum charged taps | 7,771 |

The basis omitted every optimum on 1,294 cases. Every
minimum-raw-weight row was too expensive on 1,354. Both
defects occurred together on 1,174.

## How much work does the reader expect?

Let m count taps, r be the rank of their response signatures
and b = m − r. The reader received two [iterators](search.py)
and a grammar of 700 arithmetic expressions per iterator.
Measured visits on 56 unlabeled systems consumed 1,785 and
9,088 inspections. Each iterator had one surviving expression.

* Changing the current recipe by every silent combination
  visits 2^b candidates. There are b independent changes.
* Tabulating the cheapest recipe for every response visits
  (b + 1) × 2^r − 1 extensions. Each of the first r taps
  doubles the reachable set. The remaining b taps each
  extend a table of 2^r responses.

Both models uniquely fit after the ninth calibration. The
[reader](forecast.holo) wrote the two expressions as twelve
base-four digits in the native parameters. It changed 2,096
parameters, added none, used 2,168 gradient rows and retained
1,084 numerical targets within 3e-12. It decoded the inherited
measurement programs and earlier arithmetic after the update.
The forecaster still needs the supplied interpreter and rank
features. The criterion of choosing the cheaper feasible search
was also supplied.

## Transfer

[Protocol](PROTOCOL.md) f446cb4c, [frozen model](native.py)
3198dec9, [sealed families and decisions](proposals.holo)
f9838121. An initial reload failed before any evaluation input
because an older module had the same name as the price writer.
Commit 1a1bc62b isolated the loader without changing the model.

The inputs were 96 new binary systems and 278 requests on four
independently authored NetworkX graph topologies. I supplied
the conversion into measurement problems. A sum of edge taps
with the desired endpoint difference selects edges with odd
degree at those two vertices only. Such a set contains a path
between them. A shortest path attains the bound. The sensor
saw linearly scrambled coordinates and permuted taps. Graph
names and distances stayed outside the solver.

All 748 predicted counts agreed with independent algebra.
Of those, 307 searches finished and had their entire counts
observed. The other 441 hit the budget under the fixed-method
controls. Their full counts are mathematical extrapolations.
The learned controller chose the first method on 201 requests
and the second on 45. It declined to certify 128, preserving
the inherited recipe each time. Thirty of those were already
optimal according to the later audit.

| Method | Minima certified | Taps after fallback | Visits |
| --- | ---: | ---: | ---: |
| Inherited | 0 | 2,031 | 0 |
| Enumerate changes | 209 | 1,660 | 11,029,288 |
| Tabulate responses | 98 | 1,838 | 18,732,398 |
| Fair coin | 160 | 1,710 | 14,531,163 |
| Equal budget split | 244 | 1,565 | 15,253,657 |
| Predicted cheaper search | 246 | 1,558 | 326,091 |
| Shortest combinations first | 322 | 1,446 | 4,637,065 |
| Independent optimum | 374 | 1,244 | Separate audit |

Each method had 65,536 visits per request. A visit is an inner
candidate inspection or one table extension. These operations
have unequal implementation costs. Common calibration, elimination,
memory allocation and fitting are outside those counts. A table
can hold up to 2^r entries, at most 1,024 in the controller's
selected table runs. Enumerating changes needs the stored moves
and a running candidate. All strategies shared the same inputs.
This is no claim of equal runtime or of an optimal planner.

## The next failure

On the larger networks the forecaster was correct about expense
and lacked a useful procedure. Shortest combinations first
certified 114 of those 128. On 38 other requests the learned
controller succeeded and that simple control failed. A
[retrospective check](fallback.py) used the simple search only
when the controller would spend zero. It would certify 360 and
use 1,289 taps and 2,192,129 visits. This combination was chosen
after scoring and earns no credit as a learned strategy. The
14 remaining minima cost only three to five taps.

Can the learner use counterexamples on fresh systems to invent
a search that assembles short solutions from partial ones? It
must model both success and expense, preserve every old answer
and earn any change on new networks. The scored requests remain
outside training.

The [audit](independent.py) checked all claims and the complete
silent families with a separate elimination, small-signature
breadth-first search, independent enumeration and graph distances.
FormalGen and Lean checked [four conditional statements](Prices.lean)
about preserving a response, comparing equal continuations and
counting extensions. These do not formally verify the Python
implementation. Run `python -B run.py check` with Lab Python,
NetworkX 3.6.1 and Lean 4.35.0. Both .holo files have restoration
receipts and the forecast packet has the parent and rollback
digests.

carrier: catalytic_tape
geometry: equivalent recipes for a relative measurement and the work of searching them
tape-native loop: preserve the full family through a disturbed loan, uncompute it and verify the returned bytes
repro: python -B run.py check
hardware dependency: none
