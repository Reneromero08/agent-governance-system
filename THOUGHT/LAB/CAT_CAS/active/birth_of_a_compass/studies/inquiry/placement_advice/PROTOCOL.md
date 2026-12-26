# How many messages can close the placement gap?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 price a truthful message before a shared Compass purchase
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one-way communication on a finite calibration family
OFF-FRAME: resolves the addressed private setting

Follow the first [placement results](../placement_gap/results.json).
Freeze the same adversarial transcripts, e=1, m=2k and
f=ceil(log2(k)). Change one interface. A trusted helper knows the
true support table, or just the address whose true support differs
from the clean explanation. Both parties have the same public
calibration and receiver addresses. Before the stock purchase, the
helper sends one symbol from a menu of L messages. No channel error
or side channel. Minimize the worst installed bill over all worlds.
Charge fixed-width messages separately. This is external advice,
with no claim that the buyer can compute the missing address alone.

## Predictions

Write n=m-2 and cost=(m+2)(2f+1)+2+h. A stock is fixed by the
public transcript and the message. A lower bound may allow a new
decoder when the world is revealed after purchase. For the upper
bound require one common decoder per message. Test whether

    h = 1 + floor(ceil(n/L)/2).

Every interior vertex can force BOTH its incident edges in a single
compatible world. A message covering t of these worlds should cost
at least 1+floor(t/2) ordinary upgrades, by the path lower bound.
For achievability group consecutive addresses in observed path
order. At m=62 predict six bits suffice for the individual price,
and five fail even with decoder revelation. As a control use
round-robin groups along the same order, at the same message sizes.
Predict h=ceil(n/L) for L >= 2. Both codes receive the same inputs.

* Check every integer L from 1 to n on the earlier eight sizes,
  including all possible changes and the clean explanation. Verify
  the two-edge witnesses, precise membership in the message groups,
  the upper tree against the union and the installed cost. Sample
  physical replays and exhaust small representative cases.
* Independently optimize arbitrary bins at small sizes. Allow a
  group to share stock with different decoders in the lower bound.
  Stress the difference between the implemented symbol count and
  a binary wire of the same rounded width.
* Aim to prove the lower bound on arbitrary assignments of the
  witnesses in Lean. Keep the full-table and placement tasks
  separate. Transmitting a truthful message is an extra resource.
  This experiment does not give an autonomous calibration policy.

carrier: catalytic_tape
geometry: a public order and the price of compressing placement instructions
tape-native loop: borrow, disturb, extract, restore, transmit, purchase, deploy and replay
repro: python3 -B experiment.py --check
hardware dependency: none
