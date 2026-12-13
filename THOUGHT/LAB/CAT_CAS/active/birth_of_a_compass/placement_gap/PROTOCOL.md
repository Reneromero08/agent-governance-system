# Is knowing the exact bill enough to place the copies?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 distinguish knowing the price from knowing where to pay
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous categorical samples with a global corruption allowance
OFF-FRAME: resolves the addressed private setting

Follow up [faulty calibration](../blind_supports/PROTOCOL.md) after its
first numerical run. Keep e=1, two possible letters at most, private
markers and the two designated receivers. Build the following
adversarial family before looking at deployment results.

For m=2k >= 4 ordinary targets, make observer A a natural path with
two copies of every genuine signal in calibration. At B, all odds
share one parity letter, all evens another. Targets 1 and m also
share a bridge letter. Each interior target has a second symbol
that introduces no new overlap. Record both endpoint letters twice,
each interior parity letter twice and each interior second symbol
once. Each symbol is one raw calibration return. The alphabet size
may grow with m in the mathematical argument.

## Predictions

* Every compatible table has exactly the same minimum price
  (m+2)(2f+1)+3 for f >= ceil(log2(k)). Any one interior target
  might have an incorrect secondary symbol, at most one changes.
  Removing that target should suffice for each separate world.
* A stock vector chosen before learning the table must instead
  cost (m+2)(2f+1)+2+k. Predict the gap persists even if each world
  gets its own decoder after installation. Each neighboring pair
  can become a conflict in a separately compatible world.
* On a clean continuation with r distinct interior secondary
  letters confirmed one more time, the best premium over the
  private floor should be 2+k-ceil(r/2). Test all r. The order of
  confirmation can matter. Do not treat a successful confirmation
  as something every raw query is guaranteed to return.
* Try to prove the gap grows without bound. Enumerate all compatible
  letter tables at small sizes, including singleton alternatives.
  Compare per-world prices, the shared bank and a decoder valid on
  the entire envelope. Compare the old optimizer on small examples,
  check all placements of confirmations at tractable sizes, and
  replay the physical controllers with the honest-support and
  stock checks. Use Lean where possible. Keep numerical and formal
  scopes explicit.

carrier: catalytic_tape
geometry: world-specific forced pairs and a shared stock vector
tape-native loop: borrow, disturb, extract, restore, purchase, deploy and replay
repro: python3 -B experiment.py --check
hardware dependency: none
