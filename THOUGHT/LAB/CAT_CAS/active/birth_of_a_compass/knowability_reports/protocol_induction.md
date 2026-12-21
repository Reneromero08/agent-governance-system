# The Compass turned local readings into a four-station test

FRAME: readout
OFF-FRAME: anonymous joint dispatcher tests learned from local measurements
CARRIER: catalytic_tape
REPRO: python3 -B audit_protocol_induction.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, testing whether a retained observation causes a second language expansion
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim

Research-Gate: diagnostic competitive loss and independently preregistered capability result for compass-counterfactual/024

**Capability passed. Competitive advantage failed.** The old operation
revealed which settings varied. The learner discovered how to use that
information to distinguish populations that agree at any three stations.
The hand-written comparator knew this strategy in advance and matched
every case without paying to discover it.

[Parent](protocol_language.md) · [First acquisition stop](recursive_stop.md) ·
[New protocol](PROTOCOL_INDUCTION_TEST.md) and [capability criteria](induction_capability.plan.json)
frozen at 180ac5809 · [Competition plan](../../../../_research/gates/compass-counterfactual/024.plan.json)
· [Lab outcome](../../../../_research/gates/compass-counterfactual/024.result.json)
· [Capability result](induction_capability.result.json)

## What was learned

The [learner](protocol_induction.py), [meter](audit_protocol_induction.py)
and initial checker were frozen at 64f3e65f3 before scoring. The
[service](recursive_service.py) and [interface contract](RECURSIVE_PROTOCOL_TEST.md)
carry forward unchanged. Only the executable XY[X,Y] from gate 022
was inherited. Each rack has four stations. Every station has eight
settings. The learner can ask how many distinct signatures the parent
operation produces at a setting. It can also issue a single composite
transaction and compare two anonymous endpoints to two references.
There is no access to individual identities across transactions.

The learner found a separating physical transaction on proposal 31.
It removed each station separately. All four removals broke the
distinction. It then tried all eight settings at each station, changing
one at a time. All 32 substitutions agreed with the same rule. A
parent reading of two preserved the distinction. A reading of one
destroyed it. The learner fitted that lookup separately at each
station. Seven more training devices accepted the resulting rule.

The restored [child packet](protocol_induction.holo) contains the parent
digest and the following recipe in zero-based station order. The signs
specify forward or inverse execution of the parent.

    (+3, −0, +2, +1), each at the first setting with reading 2

It contains no training addresses. The learner chose the recipe and
accepted readings. We supplied local pilots, the four-station hardware,
the composition grammar, the substitution procedure, the lookup format
and how to find the first setting satisfying a learned predicate.
The particular order and minus sign are incidental. The four components
act on disjoint workers, and inversion preserves cycle lengths.

## Why a new measurement is necessary

The two populations contain respectively the eight even and eight odd
four-bit assignments. Each station depends on just its bit. For any proper
subset of stations, flipping an unused bit pairs every even assignment
with an odd one having the same observations. The full histogram of
every such measurement agrees. Independent resets and no persistent
labels mean even adaptive sequences of these measurements stay blind.
The pilot can still report local variation shared by both populations.

For each station let a and b be the two possible local vectors of cycle
counts, including all replicas. The complete signature adds vectors.
Represent each vector as the exponent of a monomial. The difference
between the even and odd histograms is the coefficient array of

    product over stations i of (z^(a_i) − z^(b_i)).

Expanding gives every assignment with its parity sign. Integer polynomials
have no zero divisors. Thus the histograms differ exactly when **every**
station contributes distinct local vectors. Individual sums may collide.
It is essential that the service compares histograms of complete vectors,
not pooled counts of individual cycles. The proof is external to the
learner.

## The two scorecards

| Exact matches out of 96 | Ring | Grid | Layer |
|---|---:|---:|---:|
| Learned operation | 96 | 96 | 96 |
| Reverse references and rename outputs | 96 | 96 | 96 |
| Remove child, retain parent readings | 0 | 0 | 0 |
| Erase training values, resynthesize, restore clean deployment pilots | 0 | 0 | 0 |
| Erase only deployment pilot values | 0 | 0 | 0 |
| Shuffle pilot-to-setting assignments | 0 | 0 | 0 |
| Blind replanning, up to 640 distinct guesses | 19 | 10 | 10 |
| Relearn independently per device | 96 | 96 | 96 |
| Direct informed programmer | 96 | 96 | 96 |

The training intervention kept the old executable and suppressed only
the pilot values. Its 320 distinct attempts produced no installable rule.
The live run needed 31 proposals. Blinding on new devices separately
tested reliance on the relationship. The stronger blind search gets
the correct four-way form for free. Each transaction latches one
setting per station. With no informative pilots a miss reveals only
that the tested tuple failed. Before the first hit all responses are
identical. At most 640 of 4,096 independently uniform address tuples
can be hit, even adaptively. Each observed blind count was under the
separately frozen ceiling of 24. This bound assumes the blackout.
A learner with fresh pilots can reacquire the rule.

| Registered transactions | Ring | Grid | Layer |
|---|---:|---:|---:|
| Live including acquisition | 2,463 | 2,425 | 2,363 |
| Direct | 1,877 | 1,839 | 1,777 |
| Relearn on every device | 12,672 | 12,672 | 12,672 |

Live and direct spent the same 5,493 deployment calls across the three
families. Acquisition cost 586 calls, charged in each family, giving
7,251 registered live calls or 6,079 when shared once. The live bill
includes 5,973 pilots, 1,278 joint queries, 52,164 raw signed letters
and 88,680 population member evaluations before replication. Direct
used 38,142 letters and 50,856 member evaluations. The required
32-call saving in each family failed. **STOP_LOCAL_TUNING** applies
to competition. No threshold was changed or pooled.

One source of repeated work is visible in the controls. With the same
proposal seed and receipt classes, cold acquisition took exactly 132
calls on every device. The previously learned settings were not needed.
The experiment establishes a causal link for this learner under these
interventions. It does not establish unique necessity of the old formula,
invention of combinators, or open-ended growth.

## Audit trail

[Acquisition and substitutions](induction_acquisition.json) ·
[All trial logs](protocol_induction_stream.jsonl) ·
[Raw prices](protocol_induction_pairs.json) ·
[Registry projection](protocol_induction_registered.json) ·
[Independent verifier](verify_protocol_induction.py)

The earlier 023 search exhausted its declared budget. No 023 cases
entered 024. Both preflights passed before their respective acquisitions.
The 024 record took 3.377 CPU seconds including setup and all arms,
54,700 KiB peak RSS. The restored child was 1,697 bytes and logs
2,050,213 bytes. Byte restoration is checked at transport. Timings
are descriptive because the software service caches signatures.

After sealing, the verifier needed a missing JSON import and explicit
handling of the registry's joint_ prefix. The registry projection adds
only that prefix to the three raw keys. The verifier checks exact equality
of the remaining data and the seed mapping. The learner, raw artifacts,
thresholds and scores did not change. The verifier reconstructs the
permutations with the independent 022 interpreter, checks the parity
identity on all proper projections, replays the intervention choices,
and checks every claim and bill. Replay matched all five sealed artifacts.

OpenCode Go DeepSeek Flash supplied two exploratory analyses, two text
challenges and two fresh reviews. Receipts 6752416334245254fa8d7c3ca1ab04ca,
fdaa18e4b9f00933bd9a0a97ec1ac997 and fd4a0e9d9cc309c331fda7f578939b9f.
An initial OR interpretation and the claim that collisions suffice for
failure were rejected by the histogram argument above. Design, code,
scoring and verification were handled by the coordinator.

```sh
python3 -B -W error audit_protocol_induction.py check
python3 -B -W error verify_protocol_induction.py
```
