# Two readings can win more decisions and finish fewer packets

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh disclose222.py shared --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

**At 48 distinct wave readings per method, the Compass resolved
64 of 69 eligible decisions and the high-frequency control
resolved 59. The control finished 18 eligible packets to the
Compass's 17.** A reading gives the values at one wave site
on both meshes. A packet is one state described by eleven
rounded prime weights. Several decisions can use the same
reading from that packet.

This is the [registered](TRANSFER222.md) uncertainty experiment
on the **midpoint baseline**. The [primary profile rescue](BAND222.md)
receives no credit here. Widening the uncertainty is a controlled
stress test. The measured wave is unchanged. The 69 decisions
share 22 states. They are not independent samples.

## Why the original question earned zero

The midpoint reader emitted 33 times on 36 admissions. For
each of ten prime products per emission, keep the earlier
weights fixed and let the last one vary in $[-2,2]$. Is there
a single value that brings all seven gas ratios within 10 ppm
of both numerical targets? The [blind guide](t222_reach.json)
predicted 56 yes, 273 no and one open.

On packet 33, for the product through 149, the [reader chose
$t=5$](t222_requests.json). The control chose $t=100$. The
reader concluded no. The control stayed open. The fully
observed verdict was no, but two undisclosed sites on the
first mesh, $t=20$ and $50$, fell outside their assumed disks.
The hidden targets were inconsistent with the uncertainty
model. The [grade](t222_original.json) gives zero to both and
leaves the comparison untested. There is no justified
minimum price for this item. This is the original-radius
case excluded from [the subset audit](t222_questions.json).

In fact, **19 of 33** original emissions violated at least
one site radius. The corrected readings can pass the overall
.25 ppm goal and still miss the tighter local assumptions.
In [the intervention audit](t222_evaluation.json), packet 5
had three proposed passing values that missed the targets
at endpoints 127, 139 and 157. Another value could pass at
each endpoint. The yes/no label agreed despite the failed
witness. No contradiction occurred on a valid radius.

## Measuring the value of a question

At the five [enlarged levels](t222_radius.json), multiplying
all site radii by 2, 4, 8, 16 and 32 left 5, 12, 24, 47 and
78 open decisions respectively. The previous implementation
assumed zero original questions. [This adaptation](radius222.py)
keeps the original question separate and includes its first
enlarged level in the stress study. No definite result reappeared
after an open one. All first-open disks contained the recorded
targets. Packet 1 failed the fourth test, excluding seven items.
Packet 21 failed the cell test, excluding two. All nine stay
in the purchase costs and earn zero.

| Acquisition rule | Requests | Distinct readings | Eligible resolved | All charged items |
|---|---:|---:|---:|---:|
| Individual proposal | 98 | 46 | 66/69 | 66/78 |
| Individual high frequencies | 98 | 36 | 39/69 | 39/78 |
| Two shared, selected | 48 | 48 | 64/69 | 64/78 |
| Two shared, $50,100$ | 48 | 48 | 59/69 | 59/78 |

The [individual experiment](t222_stress.json) asks for each
endpoint independently. It wins at equal request count but
uses ten more distinct readings. The [shared experiment](t222_shared.json)
scores all 21 pairs on the number of proposed lists they
cover completely, then the total entries covered with
multiplicity, then increasing indices. Its [grade](t222_shared_score.json)
has 55 decisions solved by both, nine only by the Compass,
four only by the control and one by neither. Five versus ten
eligible cases stayed open. Neither method issued a false
definite decision on the eligible set. The strict prediction
of more eligible answers at equal shared cost passed on this
band. It does not imply more complete packets.

## One site each, three sites together

Packet 24 had five eligible questions. The [subset table](t222_stress.json)
gives their minimum sufficient single sites on the observed
replies. Each question retains the radius multiplier shown.

| Last prime | Multiplier | Sufficient single sites |
|---|---:|---|
| 131 | 8 | $t=5$ or $100$ |
| 137 | 16 | $t=5$ |
| 139 | 16 | $t=5$ |
| 157 | 2 | $t=20$ |
| 163 | 16 | $t=100$ |

For 137, 157 and 163 respectively, even giving all six other
sites leaves a certified opposite completion when the required
site is missing. Their union forces three sites. Buying those
three suffices for all five. The unique minimum mask is
$88=8+16+64$. The selected pair solved four questions here
and the control solved two.

Across the 22 eligible packets, twelve needed one reading,
nine needed two and this one needed three. In hindsight, at
most 68 of 69 eligible decisions can be resolved with two
sites per packet. Taking enough sites on each of these
packets requires 33 distinct readings in total given the
actual replies. That lower bound and the matching sets
are conditional on the independent disk model, each
endpoint's own radius and knowledge of which packets
qualify. The sets were found after disclosure. They do not
supply a 33-reading prospective strategy.

The all-subset calculation uses 128 masks on 78 valid items.
Of the 8,832 masks on eligible items, 5,240 were sufficient
and 3,592 admitted an explicit counterexample. The minimum
per decision was one for 68 and two for one. [Interval
geometry](t222_geometry.json) recovered all 69 individual
minima retrospectively. Independent interval implementations
rechecked [individual](t222_cross.json) and [shared](t222_pooled.json)
decisions, including 9,984 masks for each study. Opposite
completions need only be legal in these disks. There is no
claim that every such completion is a physical wave.

## Matching a ratio can still give a wrong weight

The [four unchanged rules](t222_judgment.json) each chose a
passing product on 10 eligible states. Requiring accuracy of
every used weight lowered the baseline to seven and the other
rules to eight. All three gained packet 35. Requiring every
tested weight through 163 left one pass per rule.

Among all 330 one-weight problems the full values permitted
56 gas passes and 29 simultaneous weight passes. The five
submitted changes passed the gas test, four on otherwise
eligible states. All five missed the used-weight test.
Only packet 11 also had valid original guide radii and
baseline eligibility. A successful intervention can meet
the target while misestimating the weight it changes.

carrier: catalytic_tape
geometry: price each disclosed reading once per packet and preserve the distinction between a decision and a recovered weight
tape-native loop: borrow, restore, infer the coefficients and compare withheld wave readings
repro: bash ../compass_cpu.sh disclose222.py shared --check
hardware dependency: none
