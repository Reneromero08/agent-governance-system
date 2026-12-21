# Level 3 | The Compass learned an order-sensitive measurement

FRAME: readout
OFF-FRAME: identifying anonymous dispatcher configurations by opaque response equality
CARRIER: catalytic_tape
REPRO: python3 -B audit_protocol_language.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesizing transferable instruments across noncommuting protocols
BRANCH_STATUS: OPEN
OFF_MOONSHOT: deterministic software services, no hardware claim

Research-Gate: diagnostic negative result for the registered compass-counterfactual/022 gate

**STOP_LOCAL_TUNING.** All 288 live racks were identified exactly.
Deleting the one installed instruction left zero certified racks.
The grid margin over direct random words was nine racks. The
preregistration required twelve in **each** family. No tuning or retry.

[Gate plan](../../../../_research/gates/compass-counterfactual/022.plan.json)
and [protocol](PROTOCOL_LANGUAGE_TEST.md) frozen at 21ba9ce5a.
[Learner](protocol_language.py), [service](protocol_service.py),
[meter](audit_protocol_language.py) and [independent verifier](verify_protocol_language.py)
frozen at f5c447b1e. The Lab preflight passed before discovery.
[Registered outcome](../../../../_research/gates/compass-counterfactual/022.result.json)
· [Pairs](protocol_language_pairs.json) · [Full bills](protocol_language_bills.json)
· [Discovery](protocol_language_discovery.json) · [Executable](protocol_language.holo)
· [All rack traces](protocol_language_stream.jsonl)

## What was missing from the original language

Four independent channels each expose two worker permutations. The
hidden bit on each channel reverses both verbs together. Each sensor
interns the product's cycle type as an opaque identifier. A rack holds
all 16 combinations under new names. The job is to find its complete
bijection to an independently shuffled reference, using equality only.

The original reset language permits one run of each verb, either order,
any powers, any number of experiments and arbitrary reasoning. Write
X and Y for the chosen powers. Reversing both sends XY to X⁻¹Y⁻¹,
the inverse of YX. The product YX is conjugate to XY. Conjugation
and inversion preserve cycle lengths. Thus every channel returns the
same partition in both configurations for every legal query. Induction
through an adaptive policy leaves all 16! assignments compatible.
The scores count certified mappings, so even a lucky guess cannot help.

## What the Compass wrote

On 32 training pairs of triple rotations, the program used [Folio's
region algebra](folio.py) to track unresolved pairs. All 32 remained
after the nine legacy measurements. It then evaluated 1,456 freely
reduced expressions using two signed operands, composition, difference,
transport and commutator. The learner received only opaque readings.
It selected the following syntax by elimination count and the frozen
cost and lexical tie breaks. Multiplication here denotes execution order.

    join(X, join(Y, commutator(X,Y)))
    XY[X,Y] = XYXYX⁻¹Y⁻¹ = (XY)²(YX)⁻¹

No expression through length five split any training pair. Of the
length-six expressions 48 split all 32, including 14 with three tree
operations. The spelling is not unique. The 1,605-byte restored .holo
packet carried only the selected tree as executable state, with no
training table. Its bytes were sealed before holdout generation.
The only learned instruction was applied to different powers on each
new device. No holdout fitting occurred.

**Why the extra XY matters.** This is our explanation after scoring.
Let U = XY and V = YX. The hidden reversal takes (U,V) to (V⁻¹,U⁻¹).
The plain commutator UV⁻¹ then becomes V⁻¹U, a cyclic shift with
identical cycle lengths. The learned expression U²V⁻¹ becomes V⁻²U.
Taking its inverse and cyclically shifting shows that the sensor now
compares U²V⁻¹ against V²U⁻¹. It matters which ordering is repeated.
The old equality argument no longer forces a tie. Separation still
depends on the instance. The learner selected the operation from
feedback. It did not derive this proof.

## Transfer and intervention

| Certified entire racks / 96 | Five-rings | Seven-grid | Five layers |
|---|---:|---:|---:|
| Learned operation | 96 | 96 | 96 |
| Reversed references and relabeled sensor | 96 | 96 | 96 |
| Deletion | 0 | 0 | 0 |
| All legacy observations | 0 | 0 | 0 |
| Direct commutator | 0 | 0 | 0 |
| Shortlex | 0 | 0 | 0 |
| Random single operation | 38 | 31 | 37 |
| Fresh random expression per binding | 79 | 87 | 81 |
| Margin, minimum 12 required | 17 | **9** | 15 |

All 1,152 channel pairs were noncommuting. The first binding worked
on 1,122 channels, the second on 25 and the third on five. Removing
only the instruction before deployment reproduced the full legacy
trace and abstentions. The order and labeling control produced zero
differences after normalization. The independent verifier checked the
candidate set, minimal expression costs, selection, every column via
reverse-word orbit enumeration, shuffles, decisions and bills.

The gate tests a specific meaning of language expansion. The learner
installed a reusable binary operation that exposes distinctions beyond
the original deployment language. We supplied the construction grammar,
exhaustion trigger, objective, enumerator, tie breaks and binding policy.
A system retaining the construction tools could rediscover a deleted
operation. Direct mixed-word search completed 247 racks without carrying
a learned operation. The knockout establishes dependence of this
deployment on the retained instruction. It cannot establish necessity
of this particular syntax across all possible learners.

## Full costs and limits

| Arm | Calls summed over registered strata | Input bytes |
|---|---:|---:|
| Live or relabel, each | 1,535,776 | 8,257,728 |
| Deletion | 1,497,792 | 7,613,568 |
| Legacy | 1,216,512 | 6,070,272 |
| Direct commutator | 1,511,424 | 9,408,960 |
| Shortlex | 1,511,424 | 8,576,640 |
| Random single | 1,416,992 | 9,495,328 |
| Fresh random | 1,320,704 | 7,840,224 |

Each live, deletion and relabel stratum pays the entire training bill
of 93,760 calls and 514,432 bytes. Sharing one actual training run
across all three gives 1,348,256 live calls and 7,228,864 input bytes.
The preregistered metric was complete racks at common caps. Live used
more calls than fresh random even with shared training. Longest live
word 36 bytes. No restoration failures. Each terminal column traveled
through a dirty byte buffer with hash-checked restoration. Shared
service memoization reduces simulation work only. All logical calls
were charged. Calibration and its control took 0.663 CPU seconds,
live 1.312, setup 0.343, whole record 8.304, independent verification
3.159. Record process peak RSS 51,104 KiB. Timing comparisons between
arms are confounded by shared caches. These are fixed-seed totals.

Replay from this directory. The check command compares immutable
evidence. It cannot replace the record or launch another trial.

```sh
python3 -B -W error audit_protocol_language.py check
python3 -B -W error verify_protocol_language.py
```
