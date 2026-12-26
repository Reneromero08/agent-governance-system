# How many distinctions can one observer carry?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer which observer can break collective ambiguity and price its copies
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic panels with reliable supports, binary replies and private settings
OFF-FRAME: resolves the addressed private setting

**The Compass found a cheaper way to tolerate a fault.** On a
64-family binary tree, adding the usual two copies per family to a
minimum clean controller costs 254 copies. A controller designed
around the fault allowance costs **253**, and 252 cannot suffice.
Both policies must name the exact target and keep the wiring hidden
in the deployment transcript.

| Allowed reply inversions | Standard upgrade | Minimum installed copies | Copies at the key observer |
| ---: | ---: | ---: | ---: |
| 0 | 126 | 126 | 3 |
| 1 | 254 | 253 | 4 |
| 2 | 382 | 381 | 6 |
| 3 | 510 | 509 | 8 |

The saving is modest. The change in the rule matters. In earlier
[cycle panels](../collective_obstruction/README.md), increasing the
fault allowance by one always cost exactly two extra copies per
family. Here the controller can spend some of that added capacity
to make a distinction that previously required a separate copy.

**Follow-up.** [How much calibration is worth keeping?](PACKING.md)
extends the rule to arbitrary overlaps at one receiver. In this tree,
three deliberately retained assignments out of 63 still achieve 253.
A blind observer may need 54 reliable disclosures to guarantee that
price.

## What it discovered

After calibration each observer knows which letters each target
could produce. Its own two private settings have distinct markers.
The learner gets possible letters in anonymous local alphabets.
It has to find the useful observer itself.

In the example, every observer except one can see a common letter
from all other families, possibly in different wirings. The remaining
observer, q, separates three groups of 9, 18 and 36 peers. Its
identity changed from 60 to 10 under the second naming. The Compass
found it both times and built the following four questions, written
as the answers they assign to each case.

| Target | Honest replies in question order |
| --- | --- |
| First setting of q | 0000 |
| Second setting of q | 1111 |
| Three external groups in discovery order | 1100, 1010, 0110 |

A word with two ones cannot come from either private setting under
one inversion. If a group word arrives unchanged, the corresponding
group is known and its members may still need fault protection. A
word with one or three ones can leave more than one explanation, but
each such explanation has already spent the fault. Ordinary clean
questions finish the job. The [audit](AUDIT.md) extends this logic
to any fault allowance.

## Why checking pairs misses the limit

Try to save one copy in each external group. Every pair of the three
chosen families is distinguishable by q. Every subset of size at
least two also admits a split. But two clean questions at q give
only four answer strings. They must accommodate its own two settings
and at least one string for each of the three groups. **Five demands
cannot fit into four strings.** This remains true if other questions
are interleaved, or if the controller changes its tests after every
answer. [Capacity.lower](Capacity.lean) gives the general lower bound.

## Scope and reproducibility

The result assumes reliable calibration supports, arbitrary binary
predicates, single-use copies and identical transcripts for the same
target and fault pattern. The [planner](capacity.py) checks the
specified overlap conditions before quoting a price. It can decline
an input even if some other method could solve it. Costs here count
installed copies. Calibration, planning time and worst-case questions
used in a run are separate costs.

* The [registered test](PROTOCOL.md) at `f3334550` covered 335 tree
  records in two namings. All 85 supported records were recognized
  and all 250 outside the rule declined in both namings.
* The [replay](results.json) includes 122 concrete wiring charts,
  880 priced policies, 134,672 concrete target and fault assignments
  and a separate exact search on 12 small games. The largest saving
  in the added synthetic tests was three copies.
* [Lean and FormalGen](proof.json) checked 61 declarations, 18 new.
  The general lower bound and parts of the decoding arithmetic are
  formal. The construction, recognition and exhaustive finite
  checks are described [separately](AUDIT.md).

```sh
python3 -B experiment.py --check
python3 -B proof.py --check
```

carrier: catalytic_tape
geometry: overlap classes, private alternatives and remaining binary replies
tape-native loop: borrow, disturb, extract, restore, calibrate, place, verify and replay
repro: python3 -B experiment.py --check
hardware dependency: none
