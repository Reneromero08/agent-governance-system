# Can a required service pay for its own observation?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reduce the cost of service from the prices of earlier jobs while carrying the live family
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software stopping trees with passive observation of the price of each requested service

The [cost bound](../extending_the_probe/economy.json) rules
out buying even one additional aggregate at the earlier twelve
job horizon, if the only savings come from shifting the search.
This pilot asks if an ordinary paid result can carry enough
information instead. Use the [inherited cost law](../extending_the_probe/next.holo)
and the same binary jobs. Assume the software counter normally
returns one price on completion of each job. Keep all earlier
scored jobs out of development.

## Information contract

Service must be correct for every origin. Any placement of a
valid translated diagnostic procedure preserves its decisions.
A price certificate has a stricter requirement. Only certify
a placement as cheapest before service if it achieves the
minimum for every surviving origin. If the contract demands
that certificate, withhold an uncertified decision. A separate
cost comparison permits the same correct service in a placement
whose price could be suboptimal. Do not count post hoc success
as a certificate.

The hidden placement is fixed within each stream. The meter
has a constant unknown zero. Keep every possible origin with
its implied zero after the first job. Compare all prices to
the first. For a proposed shift k and origin s, the predicted
difference is the current job's excess at s XOR k minus the
first job's excess at s XOR its shift. After each price keep
all consistent origins. A comparison policy gets the true
zero free. Origins are equally weighted at the start.

## Development pilot

Use 16 fresh streams at rank three with 12 tasks each and
all 64 origins. Each stream contains four jobs of each kind
in a fresh shuffled order. Include a stream of affine tasks
as a negative control. Measure cumulative purchases above
the clairvoyant minimum, the number of jobs with a prior
minimum certificate, the number of origins remaining, and
whether the correct two-member family is ever lost.

Compare never changing the placement, minimizing expected
current cost, and breaking ties for current cost by minimizing
the sum of squared reply-cell sizes. Compare against a free
known zero and also permit a one-job preview in a separate
control. For each stream's first three jobs compute the best
achievable total under difference-only feedback with the
three requests announced together. By translation symmetry
the first action can be fixed to zero. Enumerate every second
placement and every conditional third placement. Count
strict gaps to the preview optimum. The pilot is exploratory.
All search rules above are supplied.

carrier: catalytic_tape
geometry: unresolved translations of a decision tree under ordinary service
tape-native loop: acquire replies on software decks and reverse borrowed registers with digest checks
repro: python -B run.py check
hardware dependency: none
