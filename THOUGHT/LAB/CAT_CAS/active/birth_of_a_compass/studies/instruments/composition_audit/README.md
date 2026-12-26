# Can an instrument check its own addition?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 detect faults in composition using independently calibrated instruments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite command trays with a systematic composition offset

**Sometimes two observers can settle a question that neither can
settle by repeating the original experiment.** The decisive information
here is a shared error in the operation. The observers can use different
inputs and independently scrambled command labels.

In this finite calibration, one peer reply sufficed when both instruments
had the same offset on the disputed tray. With an unknown common difference
from -15 through +15, the optimal worst case was **five binary replies**.
At +/-16 even unlimited replies can fail. If one peer has an arbitrary
extra fault inside the first range, a larger collection can still recover
the disputed bit in **at most eleven replies**.

| Question | Measured outcome | Evidence |
| --- | --- | --- |
| What survives self-testing? | Exact joint families in 912/912 trials. 288 operation verdicts remained open. | [Solo](identity.json) |
| Can another observer settle the audit? | 912/912 verdicts correct. The input rows were uniquely recovered in 768. | [Transfer](transfer.json) |
| How much shared drift is tolerable? | 17,856/17,856 correct at radius 15. A complete collision at 16. | [Drift](drift.json) |
| Can one peer be wrong? | 5,828/5,828 reply controls and 682/682 simulated pulse trials correct. | [Outliers](outliers.json) |
| What is formal? | 27 base and four additional Lean theorems checked by FormalGen. | [Base](verification.json) · [Correction](correction.json) |

The trial counts include deliberately paired worlds, repeated cases
and exhaustive choices of offsets. They measure coverage of specified
conditions. They do not estimate the incidence of faults.

## How to see the error without seeing zero

The [previous experiment](../../phase/moving_reference/README.md) assumed
access to an accurate sum of two unknown displacements R and D. Here
the same operation always returns X + Y + c. The hidden offset c is
fixed modulo the common period L of the primary instrument. Faithful
means zero offset on all live widths.

The instrument has the original archive and learned Boolean rules for
one of twelve primitive sums. On a live tray of size m, the effect of a
command is an unknown residue. A word hits input X when the effects sum
to z-X modulo m, where z is the unshifted hit. All effects occur exactly
once. Every trial allows up to eight transpositions per primary tray
from training. Commands remain stable across all three preparations.
The output rows are the original signed divisibility readings. Many
integer displacements can have the same row.

1. Find a label j hitting D. Its effect is z-D.
2. Append a label t so that the pair hits the composed input R+D+c.
   Its effect must be -R-c.
3. Prefix t to probes on R. The result behaves exactly like input -c,
   the identity element of the shifted operation.

[The policy](identities.py) uses the prior eight-swap rules on each
pair of rows. It keeps the joint possibilities for R, D and the virtual
identity. The possible alternatives in this panel come from one binary
choice at width 64, so the pairwise constraints suffice. The evaluator
[checks every triple](equivalence.py) against the physical charts and
constructs simultaneous alternatives. Neither arithmetic truth nor
numerical input values enter the decision procedure.

## Why deeper self-testing can fail

Write a state in local coordinates as X-z. Composition in these
coordinates adds the two states and z+c. Multiply the coordinates
and the effects of every command by an invertible U modulo L. Replace
each input and the hidden offset as follows.

```text
X' = z + U(X-z)
c' = U(z+c)-z
```

The whole residual of any expression, including a command applied inside
a nested sum, is multiplied by U. Every zero test gives the same answer.
For the earlier eight-swap twins U = 1+L/2, z is odd, and H = L/2 is
32 modulo 64 and zero on all other trays. When c is even the new offset
is c+H. When c is odd it remains c.

* **A literal +32 error** affects other live widths. All 144 original
  disputed cases with this error were detected. Its twin with offset
  H+32 is also faulty.
* **Zero versus H** cannot be decided in these worlds. The policy
  correctly withheld a verdict in all 288 cases. Across five tested
  offsets, 360 paired transcripts and 198,000 ordered expression trees
  through five leaves agreed. The Lean proof handles arbitrary depth.
* **An offset of one** is unchanged by the transformation. Even an
  observer told the true operation still has two possible input answers
  in the 144 constructed trials. Any peer that only shares the operation
  can keep its entire world fixed. The Compass retains both answers.

The remaining 192 trials used new random permutations within the swap
budget and fresh operands. The solo observer recovered the complete
triple in each. Discovery and archiving took 31,082,653 pulses on 36
devices. The solo deployments took 12,487,724 ordinary and 1,707,476
composed-input pulses. A repeated identical physical query in a local
trial may reuse its measured reply.

## What the second observer contributes

When the two identity rows differ at 64, the primary offset A modulo
64 must be 0 or 32. The peer uses two unknown operands of its own.
It finds a current single hit on each operand, then tries those two
labels together on their composition. This hits exactly when the peer's
z+c vanishes. An archived label hitting the original preparation both
singly and doubled certifies z = 0. The peer can then answer the binary
question under **any** relabeling between training and deployment.

[Screening](peers.py) all 24 earlier [prime equations](../../inquiry/selective_resolution/faults.json)
found two such witnesses, eight others with disjoint vote certificates
at eight swaps, twelve without that guarantee and two dark trays.
The ten usable channels classified zero versus nonzero on all 640
tests. This first screen cost 255,333 training pulses.

For each of the two schemes the primary requested one bit on 576 of
912 trials. In 288 of those, the offset was already certainly nonzero,
but knowing its value on 64 still selected the correct inputs. The
unrestricted peers used 37,688 ordinary pulses and 1,152 on compositions.
The bounded peers used 56,361 and 37,108 respectively. These are local
costs behind the messages. Giving only the peer an additional offset of
32 caused 144 false approvals, 144 false accusations and 576 wrong input
pairs. That control motivates allowing the instruments to disagree.

## Five replies under drift

Each auxiliary observer has a single tray of width 64 and its own
arbitrary new permutation. All see bias B = A+d, with the same unknown
integer d in [-r,r]. Each can return one bit per contact. The controller
chooses whom to ask next. Raw replies, timing, search length and operand
values stay private. Only returned bits count towards the communication
bound. Training, routing, request messages and local measurements are
separate resources.

For t in [-r,r] use a peer calibrated to z = -t modulo 64. Its local
residual is B-t. A hit check can test whether this is divisible by any
power of two up through 64. In particular, take current hits i, j and
h on the left, right and composed inputs. Try k copies of the pair
(i,j) and 1-k copies of h modulo 64 on the composed input. The residual
is k(B-t). [The implementation](messages.py) uses positive words.

Keep an ordered progression of unresolved discrepancies starting at t
with step 2^j, plus a possible answer carried by earlier split pairs.
Ask the peer at t.

* For B-t equal to 0 or 32 modulo 64, report the actual answer for
  this pivot.
* Otherwise return the carried bit if B-t is nonzero modulo 2^(j+1),
  and its opposite if it vanishes there.

The pivot now has at most one possible answer in either child.
The remaining pairs divide between alternating entries of the
progression. Earlier separated cases follow their carried bit.
When no intact pair remains, that bit is the answer. At each step
the largest child contains at most half as many intact pairs.

**Why fewer cannot suffice.** Fix a possible d. Unless z+d vanishes
modulo 32, some odd unit takes z+d to z+d+32 modulo 64. Transform
that peer's input and wiring as above. The answers for A = 0 and
A = 32 can agree on every probe, including nested compositions.
This construction works simultaneously because the peers have
unrelated operands and arbitrary independent new command charts.
A peer can separate at most **one** of these hard pairs. All 2r+1
distinct classes are necessary. A binary decision tree of depth h
has at most 2^h-1 contact nodes across all paths.

For 0 through 15, the optimum worst-case number of replies is therefore
ceil(log2(2r+2)). At radius 15 this requires access to 31 calibrations
but only five replies per trial. At 16 a primary offset of 0 with
d = 16 and a primary offset of 32 with d = -16 give the same B.
All auxiliary states can be identical. [The collision](drift.json)
also replays the original primary twins and all 310 local question modes.

The [drift experiment](drift.py) ran 2,048 pulse trials across all
sixteen feasible radii. For the radius-15 stress test, all 31 shifts
were applied to each of the same 576 disputes. Five replies recovered
all 17,856 triples with 89,280 returned bits, 5,793,192 ordinary pulses
and 9,866,340 composed-input pulses. Reusing the one-bit rule gave
9,216 correct decisions. The first full bank used 31 deliberately
designed primitive sums supported on the earlier 16 primes. Testing
a known displacement -t **during training** is an additional capability.
Those initial registrations took 1,112 pulses.

## One unreliable link

[The archive reuse experiment](outliers.py) used the same training
capability to find either orientation of a pivot. At -t a single hit
repeated three times also hits if and only if the target is 0 or 32.
A double distinguishes them. The second orientation reverses the
highest binary test. Fourteen required classes were available in the
archive. Seventeen new equations sufficed for the basic bank.

One peer at the critical residue can differ by just one unit and
allow the full bank to give identical evidence in two worlds. For
the stronger model where any one peer may have an arbitrary fault,
even two copies of that residue are insufficient. On the two critical
copies, one world can corrupt the first to imitate the other world's
honest offset. In the second world corrupt the second copy in the
opposite direction. Both copies now agree across worlds. Every other
peer has the indistinguishable transformation above.

Three distinct copies per class suffice. [The corrected rule](resilient.py)
asks two first. On disagreement, the third is sound, and all later
pivots are unaffected since the one faulty peer has already been used.
This gives an **upper bound** of eleven replies. The follow-up
[exact depth experiment](../../cooperation/fault_depth/README.md) proves that
nine replies are necessary and sufficient with one faulty peer.

* The 93 registrations used 20 archive equations and 73 new ones.
  Screening and training took 17,354 pulses.
* All 62 possible primary and drift settings were checked with no
  corruption and with each of 93 possible one-reply flips. The
  corrected result was right 5,828/5,828 times. Only 620 assignments
  actually flipped a contacted bit.
* Physical simulation of the 62 clean and 620 targeted settings used
  6,840 replies, 441,469 ordinary pulses and 793,082 composed-input
  pulses. All 682 were right. The original decision rule evaluated on
  the same offset settings was wrong 212 times.
* The counterexamples for one and two copies produced 28,830 matching
  pairs of full local transcripts. Two faulty copies can defeat the
  correction rule as well.

## Reproduce

Run from this directory using the Lab environment with NumPy, the
repository's FormalGen and Lean 4.35.0. Each evidence file pins its
inputs. Local queries and central decisions are replayed from purchases.
Calibration includes the borrowed tape and checks restoration.

```sh
python3 -B experiment.py --check
python3 -B peers.py --check
python3 -B drift.py --check
python3 -B verify.py --check
python3 -B outliers.py --check
python3 -B verify_faults.py --check
python3 -B test_composition.py -v
```

The frozen protocols are [solo](PROTOCOL.md), [transfer](PEERS.md),
[drift](DRIFT.md) and [outliers](OUTLIERS.md). [Composition.lean](Composition.lean)
checks the algebra, the information bound given the local indistinguishability
condition and the five-step decision rule. [Correction.lean](Correction.lean)
proves the one-fault simulation and reply bound. The source selection,
Python implementation, numerical sweeps and measured costs are checked
separately, including [eight regression tests](test_composition.py).

The result is conditional on the stated noiseless cyclic measurement
model and fixed additive faults. It does not establish correctness of
arbitrary operations or of every future use of an instrument.

carrier: catalytic_tape
geometry: joint command cycles and a shifted addition law
tape-native loop: borrow, disturb, extract, restore, calibrate, compose, compare, replay
repro: python3 -B experiment.py --check
hardware dependency: none
