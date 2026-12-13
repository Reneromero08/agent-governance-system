# Can the observer predict which wave reading to ask for?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh geometry220.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

**On first exposure to the original panel the Compass had no
questions to ask.** The [prediction](TRANSFER220.md) of at least
one open endpoint failed. The [supplementary stress test](RADIUS220.md)
then gave a comparison on the same data with hypothetical
uncertainty. The proposed rule resolved 48 of 59 eligible questions.
The control resolved 29.

### A single remaining weight

The [original reader](BAND220.md) submitted 32 packets. Each
offered ten products ending at 109, 113, 127, 131, 137, 139,
149, 151, 157 or 163. Keep the earlier coefficients fixed.
Can the final weight alone be moved in $[-2,2]$ so that every
gas ratio is within **strictly** 10 ppm on both comparison
meshes? The unknown appears in one reciprocal affine factor.
Clearing denominators turns each squared relative error test
into a quadratic inequality. We require a common value at all
sites and keep unresolved bounds open.

The [blind forecasts](t220_reach.json) classified 49 of 320 as
possible and excluded 271. The [measurements](t220_evaluation.json)
agreed with all 320. Two packets violated the radius premise.
On 300 valid-disk cases there were no false definite answers.
The 28 packets eligible under all original checks gave 43
possible and 237 excluded endpoints. Requiring every used hidden
coefficient to agree within .03 reduced the 43 to 26.

Ten eligible packets already had a passing product. On the
remaining 18, the rule proposed three changes and excluded a
one-weight repair on 15. **All three repairs passed the gas
test. All three failed weight accuracy.** No choice at any
of the ten endpoints for these three packets can meet both
requirements with the earlier fitted weights fixed.

| Packet | Changed weight | Worst gas error, ppm | Worst weight error |
|---:|---:|---:|---:|
| 10 | 139 | 9.898 | .253 |
| 16 | 163 | 9.841 | .947 |
| 22 | 163 | 9.969 | 1.083 |

The tests concern ratios on the convergent side of the model.
A successful numerical adjustment here does not establish that
the observer recovered a Hecke coefficient.

### First loss of a definite decision

The [stress protocol](RADIUS220.md) was registered after seeing
zero original open endpoints and before the comparison waves.
At radius multipliers 2, 4, 8, 16 and 32, the numbers
open were 5, 8, 15, 33 and 68 of 320. No open endpoint closed
again as uncertainty grew. Each packet and prime endpoint was
asked about once, at its first open level. The original question,
tolerance and underlying numerical targets stayed unchanged.

The [rule](theory218.py) asks for the first site already
impossible at the tighter tolerance, or for the sites setting the
two outer limits. The control asks for the same number of sites
at the highest nonreal frequencies. One request discloses the pair
of readings at that site. Every order was fixed before the
[comparison waves](t220_waves.json). Replies were restricted to
that endpoint and method. The two readers committed decisions
before the grader consulted the full answers. See the
[replay and filename correction](REPLAY220.md).

All 68 questions received replies and had valid enlarged disks.
Nine questions belonged to packets disqualified by the original
fit checks. They remain in the denominator. The 59 eligible
questions share 20 packets.

| Measure | Proposed sites | Highest frequencies |
|---|---:|---:|
| Requests across 68 questions | 91 | 91 |
| Distinct packet and site pairs | 39 | 31 |
| Raw definite answers | 57 | 36 |
| Credited on the 68 questions | 48 | 29 |
| Requests on the 59 eligible questions | 77 | 77 |
| Distinct packet and site pairs on those 59 | 36 | 29 |
| Eligible yes / no / open | 17 / 31 / 11 | 15 / 14 / 30 |
| Credited at the minimum cost | 31 | 17 |
| Credited with excess requests | 17 | 12 |
| Wrong definite answers | 0 | 0 |

On the eligible cases both solved 27, the proposal alone
solved 21, the control alone solved two and neither solved nine.
The strict gain is a result at matched cost **per question**.
Savings from reuse across products would change this comparison.
These correlated cases do not provide 59 independent trials.

| First multiplier | Eligible | Proposed resolved | Control resolved |
|---:|---:|---:|---:|
| 2 | 5 | 5 | 5 |
| 4 | 2 | 2 | 1 |
| 8 | 5 | 5 | 2 |
| 16 | 13 | 12 | 6 |
| 32 | 34 | 24 | 15 |

[Packet 0 at 157](t220_stress.json) needed only $t=20$.
The proposal found it. On packet 4 at 127 the same single
site was insufficient. The minimum was $t=5$ together with
$t=20$. For packets 11 and 23 at 163, the control won by
asking at $t=100$. The proposal missed that site both times.

### All subsets versus a geometric shortcut

The [independent interval calculation](t220_cross.json)
checked all $68\times128=8,704$ subsets. There were 5,150
sufficient subsets and 3,554 with a verified alternative
completion reversing the answer. None were unresolved. For
the 59 eligible questions these counts were 4,382 and 3,170.
Each sufficient answer has a passing witness or an exclusion.
Each smaller-than-minimal set has a counterexample. The
alternatives need only satisfy the uncertainty disks. They
may not describe an actual automorphic form.

Of the 59 eligible questions, 54 needed one reading and five
needed two. All five two-site cases were yes cases. A total
of 64 separately billed readings would have sufficed with
knowledge of the answers. Allowing shared readings across
endpoints of the same packet reduced that retrospective
minimum to 32. This latter count keeps the sitewise
uncertainty model for each endpoint. No original decision
used another endpoint's reply.

The [geometric reconstruction](t220_geometry.json) found a
minimum set on all 59 with 269 candidate checks. For a yes
case, scan gaps between interval endpoints and ask for the
sites whose sufficient intervals omit a shared witness.
For a no case, try no disclosure, each singleton, and then
the pair in a direct obstruction. The cost counts candidate
checks, excluding construction of intervals and the exhaustive
verification. All 59 had positive quadratic curvature bounds.
The tolerances used in the shortcut are conservative. The
full subset calculation validates optimality on these cases.
This analysis used the answers.

### Why two readings change the logic

Suppose each allowed value of an unseen reading defines a
constraint on the same unknown real weight $x$. Disclosing a
site fixes both recorded readings there. At every other site
allow the two values to vary independently over the same
nonempty uncertainty set. Allow independent choices across sites.
Require every recorded value to be admissible.

One claim says that **each possible completion has a fit**.
Another says **one weight fits all completions**. In general
one could need a different weight in each completion.

Assume instead that whenever the full collection of constraints
has no common solution, some pair already conflicts. They can
come from the same site. Then the two claims are equivalent.
Indeed, a pair witnessing failure can occur together in one
completion. At an undisclosed site we have two slots, so even
two different constraints at the same site can both occur.
That completion cannot have a fit. The converse follows by
using the common weight in every completion.

The [Lean proof](TwoReadings.lean) makes this pair assumption
explicit. For the one-weight gas task, positive leading
coefficient makes each strict quadratic test an open interval
or the empty set before clipping. A single impossible constraint
suffices. Otherwise, over finitely many compact disks with
continuous coefficients, the largest left and smallest right
endpoints are attained. After including the fixed design bounds
one or two constraints suffice to witness emptiness. For infinite
families of open intervals without attainment, pairwise overlap
alone is inadequate.

Call a site risky for $x$ when at least one allowed reading
there defeats $x$. For a recorded **yes** case, the least number
of sites that suffice to establish yes equals

$$
\min_{\text{weights fitting the recorded answers}}
\#\{\text{sites risky for that weight}\}.
$$

In one direction disclose all risks of the chosen fit. In the
other direction the equivalence gives a common weight whose risks
must be among the disclosed sites. This formula describes the
price **after** the recorded replies are known. It does not tell
the observer which questions to submit in advance.

If the two readings must coincide, the conclusion can fail.
Let one permitted reply demand $-1<x<0$ and the other demand
$0<x<1$. Every tied pair admits a fit. No one weight works for
both. Lean verifies this counterexample too. A [finite
cross-check](t220_paired.json) exhausted 110,592 disclosure
choices on 13,824 small inventories. The two actual integration
meshes approximate the same function. Independent motion is a
conservative uncertainty model here. The statistics of the two meshes may differ
from that model.

carrier: catalytic_tape
geometry: coverage of risky sites for a common coefficient under paired uncertainty
tape-native loop: borrow, restore, infer the coefficients and compare withheld wave readings
repro: bash ../compass_cpu.sh geometry220.py --check
hardware dependency: none
