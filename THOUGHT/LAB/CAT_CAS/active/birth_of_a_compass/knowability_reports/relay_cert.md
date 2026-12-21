# Finding every state can still leave the controls unknown

FRAME: readout
OFF-FRAME: response prediction on finite switch panels
CARRIER: catalytic_tape
REPRO: python3 -B audit_relay_cert.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, using measured contradictions to design later tests
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible circuits, no hardware claim

Research-Gate: diagnostic registered stop on cost, causal effect and rare-panel coverage

[Persistent goal](GROWTH_TEST.md) · [Frozen test](RELAY_CERT_TEST.md) 5637d6bf7 ·
[Controller](relay_cert.py) and [verifier](audit_relay_cert.py) 423cbe096 ·
[Ledger](relay_cert_stream.jsonl) · [Transfer](relay_cert.holo) ·
[Pairs](relay_cert_pairs.json) · [Gate](../../../../_research/gates/compass-counterfactual/009.result.json)

**Stop this cost proposal.** The Compass certified the previously
missed light in 39,993 readings out of 40,000. On the six fresh panels
it certified four and refused two. Both refusals were justified even
though it had reached every state. A simpler strategy cost less in each
fully solved family. Zero externally necessary links in 21 removal tests.

## The most useful surprise

On the earlier device the light was seen 45 times. On the last fresh
device it was also seen 45 times. Each had 4,096 distinct reachable
states. The first set of hits established 36 independent ways to
leave the state unchanged. The second established only 33.

There are two different tasks. One is learning the response at every
point. The other is learning how each available action moves between
those points. Every rare-light case eventually had a complete table
on 12 independent buttons. In the failed cases, three more action
directions still had no determined place in that table.

| Device | Hits | Independent neutral combinations | Free directions | Compatible response functions |
|---|---:|---:|---:|---:|
| Old failure, retrospective | 45 | 36 | 0 | 1 |
| 984105 | 42 | 33 | 3 | At least 6,388,453,973 |
| 984106 | 45 | 33 | 3 | At least 792,492,332 |

These are lower bounds from [the post-score audit](relay_cert_limits.py)
using just the paid settings, responses and selected buttons. All models
obey the stated capacity and switch laws. The auditor constructed two
concrete completions for each failed case. They match every paid reply
and disagree at untried setting 601295431842 or 70368761086981,
respectively. No later analysis changed a scored prediction.

## How an old disagreement proposes a question

Use + for composition of switches. Repeating an action cancels it.
Store representatives spanning B. For each nonzero d in B, retain a
physical setting y where f(y) differs from f(y+d). Any two representatives
are distinguishable by translating such a witness. Thus they reach
distinct states, even if their immediate readings coincide.

Suppose u could act like either p or q. Retrieve the witness y for
p+q. Ask at y+p+u. The two predictions are f(y) and f(y+p+q).
At least one is wrong. Compare all surviving roles at that offset.
Rejecting p supplies an actual witness for u+p. If every role is
rejected, all new directions in the enlarged span already have
witnesses. The library doubles and can generate another experiment.

A surviving role can still be wrong while there is room for an
unseen state. The controller first checks its paid evidence, then
carried challenge settings, then fresh uniform settings. A discrepancy
is localized by [Vantage](vantage.md) to reject the last role of
one button. This forces another expansion. In the old failure the
first unexpected response repeatedly contradicted revised models.
The learner used it to initiate multiple distinct tests.

With R representatives for at most R reachable states the chart is
complete. An unknown button must take home to a representative. By
commutation it then acts as that same translation everywhere. Witnesses
reject all but one role, which is enough for a certificate. A model is
released only after every button has a role and the entire table is
measured. The evidence verifier checks each inequality, displacement,
rejected alternative and surviving model without the simulator. The
independent physical verifier checks joint reachability and minimum
program lengths. This conclusion depends on the supplied upper bound,
deterministic readings and reversible commuting binary controls.

## What a clean streak can guarantee

For any two different response functions on the switch cube, each
implemented with at most R reachable states, their disagreement has
uniform probability at least 1/R. To see this, choose a disagreement x.
Let U and V be the combinations fixing the home state of the true and
candidate systems respectively. Each has at least a 1/R share of all
settings. Commutation means these combinations fix every reachable
state of their respective systems.

The candidate is constant on x+V. If the truth is also constant there,
every point in this set disagrees. Otherwise take v in V with different
true responses at x and x+v. For every u in U, the two points x+u
and x+v+u have different true readings and identical predictions.
The pairs are disjoint because v is outside U. Thus at least |U|
points disagree. A solitary light versus a constant attains the bound.

For a frozen wrong model k independent random tests all miss with
probability at most (1-1/R)^k. Up to 13 candidate stages are possible
because each revision doubles the span through at most 12 dimensions.
Use k = ceil(log(0.01/13)/log(1-1/R)) for a union bound of one percent
per device under independent uniform sampling, conditional on the
earlier transcript at each stage. Fixed replay seeds do not constitute
a statistical validation. On the constant control the learner made
29,366 draws plus five other distinct measurements and withheld
certification. The clean streak is never treated as exact.

The finite check compared all 32,640 unordered distinct pairs of binary
three-switch tables. The lower bound held throughout and was tight for
1, 112, 560 and 1,024 pairs at ceilings 1, 2, 4 and 8 respectively.
[FormalGen](relay_cert_proof.py) verified [three conditional Lean
lemmas](RelayCert.lean) about paired errors, a constant region and
eliminating alternative roles. The group counting argument, independence
assumption and software implementation lie outside the Lean proof.
Certificate `7523b333bc0650c8a28996512e7feb9c7c36d9e869afbde05b46afe1a38ee63c`.

## Reconstructing the two refusals

The complete chart has one lit point. Adding the difference of any
two hits takes that state back to itself. Because the system is
commutative and every state is reachable, the difference acts as
identity everywhere. The span of those differences is disjoint from
the 12 selected directions. Extending their joint span to 48 leaves
three free command roles a,b,c in the new cases. They take values
in the 4,096-point chart.

Express each paid setting relative to the hit. Every miss outside the
known span excludes one value for a nonempty sum of a,b,c. For each
surviving a, compute the remaining sets B and C of possible b and c
and the forbidden set D for b+c. At most |D| partners are excluded per
item. Thus at least min(|B|,|C|) times max(0,max(|B|,|C|)-|D|) choices
survive. Sum over a. Different choices really are different response
functions because a free button combined with a chart translation can
be made to hit in one world and miss in the other.

This also exposes a limitation of the **claim** being requested.
Both failed panels already had executable settings for lighting and
extinguishing the lamp. The learner declined to claim every prediction
and a shortest control. Knowing one way to act is weaker and potentially
valuable. The experiment did not permit partial credit.

## Cost and attribution

Each entry counts paid readings, forward and reverse button presses,
and one execution and undo per reachable output for certified devices.
No penalty is included in the actual work column. Uncertified devices
are billed 3,880,000 in the gate. All arms exhausted their allowances
on the two fresh rare cases.

| Device | Live readings | Actual work | Ordered | Shuffled | Cold | Longest derivation |
|---|---:|---:|---:|---:|---:|---:|
| 984101 | 1603 | 49937 | 76323 | 27678 | 53929 | 4 |
| 984102 | 1592 | 43154 | 94499 | 36022 | 50973 | 3 |
| 984103 | 2206 | 66556 | 65221 | 68307 | 58030 | 5 |
| 984104 | 2202 | 69240 | 68034 | 66115 | 68743 | 3 |
| 984105 | 40000 | 1448522 | 826290 | 1462344 | 1448518 | 3 |
| 984106 | 40000 | 1408666 | 953062 | 1316522 | 1408670 | 3 |

A derivation edge required a previously unpurchased test selected using
an earlier witness. The longest had five edges. In all 21 replans
disabling a parent as a selector, the learner still found a measurement
distinguishing the child displacement. Reversing scalar labels changed
zero live purchase traces. The registered comparison stops. No tuning.

I supplied the switch algebra, capacity ceiling, witness transformation,
sampling bound, bisection, tie order and control compiler. The controller
chose the witnesses, representative buttons and when to refuse. It
carried an order and challenge suggestions in .holo, rechecking all
evidence per device. The old packet provides two suggested settings.
Its constant model is treated as an untrusted starting hypothesis.
The retrospective recovery was a new calibration on the old device,
not a fresh generalization result.

## Replay

    python3 -B audit_relay_cert.py check
    python3 -B relay_cert_limits.py
    python3 -B relay_cert_proof.py

The ledger includes live measurements, candidate tests by lineage,
control receipts and hashes for regenerated evidence. The largest
serialized role evidence in a fresh live run was 3,063,208 bytes.
Recording with all arms, counterfactuals and checks took 11.66 s
elapsed, 13.03 s user and 0.10 s system at 86,688 KiB peak. Replay took
10.93 s elapsed. Ledger SHA-256
`6f9a2c9ccbaec52e8bd71341412c3c35fce545f6d00eda6bd8acac9720129354`.
Go dispatch could not acquire managed Scratch. I worked locally.

The next structural question is whether the learner can discover when
equal observations justify a reusable identity. Equal readings alone
do not suffice. The proof here relies on a reading with a unique
preimage in a certified complete chart. The post-score investigator
made that inference.
