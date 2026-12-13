# Learning from the work already owed

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reduce the cost of service from the prices of earlier jobs while carrying the live family
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software stopping trees with passive observation of the price of each requested service

Ordinary service prices helped the reader place later jobs
without buying any extra full-population readings. The useful
information came at a price. Some early placements were
correct ways to do the work but could not be certified cheapest
before starting. Requiring that certificate on every job
eliminates the source of new information here.

## Comparison

The [pilot](PILOT.md) uses the previous learned cost expression,
the full signed stopping tree at rank three, and 16 fresh shuffled
streams of twelve jobs. Each arm encountered every one of 64
possible origins per stream. Regret is the sum of purchases above
an oracle choosing the cheapest shift for each actual origin.
The fixed-placement arm records observations but always chooses
zero. Other arms can change placements. A certificate counts
only if every live origin agrees before service.

| Policy | Extra purchases | Cheapest in hindsight | Certified in advance | Exact final pairs out of 1,024 |
|---|---:|---:|---:|---:|
| Fixed placement | 71,064 | 4,778 | 3,454 | 1,016 |
| Greedy expected price | 20,664 | 9,714 | 8,052 | 1,024 |
| Greedy with informative ties | 20,360 | 9,824 | 8,186 | 1,024 |
| Greedy with a free base price | 18,384 | 9,928 | 8,232 | 1,024 |
| One job of preview | 19,952 | 9,826 | 8,184 | 1,024 |

Each ordinary arm paid for 12,288 jobs. These are differences
in excess cost over that common work. The 50,400 saved by
greedy over fixed placement average 4.10 purchases per job.
Greedy and the informative tie rule reached the exact remaining
pair on every stream and origin by job ten. Only the known-base
arm received an absolute reference. The twelve affine controls
were all cheapest everywhere and never narrowed the family.

On the first three jobs the best plan given all three requests
in advance lost 16,088 purchases to clairvoyance. Greedy lost
16,360 and the tie rule lost 16,304, missing the optimum in
seven and six streams. The rolling preview policy lost 16,408
on those jobs. Its third decision can trade against the fourth
job. The [enumerator](run.py) independently checked all second
and conditional third placements under difference-only feedback.

## Why the stricter goal stalls

The unknown origin s acts on an adjustment k by XOR. Every
origin permits the same set of effective placements. The lowest
possible total is therefore identical for every origin. From a
full family, a universally cheapest shift can exist only when
the whole price table is constant. If shared minimums are the
only observations, every possible origin produces the same
history by induction. Even choosing the next job adaptively
from that history cannot break the tie.

The [strict check](certainty.json) found 13 of 192 distinct
stream positions admissible with that constraint. It would
defer the other 179 and preserve the full family. The check
counts positions, without assuming all functions are distinct.
In the permissive tie policy a later certified job could still
help interpret an earlier uncertain placement. In 176 of the
12,288 cases a constant current price distinguished possible
offsets from the first job. This does not occur in the strict
history starting with no observations. FormalGen and Lean
checked [the conditional claims](Certainty.lean), including
invariance to a common offset. The job and origin enumeration
is computational.

## What changed and what remains

The reader used the inferred cost law from the
[earlier weights](../extending_the_probe/next.holo). The
experimenter supplied the passive channel, cost comparisons
and all policies. There was no new weight update. This
small-family pilot establishes feasibility and identifies a
limitation. It gives no evidence of self-invention of these
procedures. Only one billed job occurs per step. The verifier
computes all counterfactual prices for comparison outside
the controller. The [family record](families.holo) preserves
the live groups, decisions, certificates, meter receipt hashes
and terminal families. Each bill was read through restored
borrowed registers. Replay [the totals](pilot.json) using
`python -B run.py check` and the strict control using
`python -B certainty_check.py check` under Lab Python.

Next measure whether the distribution of purchases over time
can vary under an invariant total, whether a reader can locate
that signal, and what observation cost it actually incurs.
Any additional reading must be identified as a change of
access. The old aggregate alone cannot provide it.

carrier: catalytic_tape
geometry: unresolved translations of a decision tree under ordinary service
tape-native loop: acquire replies on software decks and reverse borrowed registers with digest checks
repro: python -B run.py check
hardware dependency: none
