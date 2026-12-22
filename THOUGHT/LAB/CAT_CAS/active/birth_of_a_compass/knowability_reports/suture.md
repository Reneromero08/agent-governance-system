# A fixed script can earn arbitrarily many discovery links

FRAME: readout
OFF-FRAME: anonymous streaming syntax repair on two software parsers
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_suture.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, use corrections as experiments behind an earlier failure
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software syntax channels, no hardware claim

Research-Gate: diagnostic exact access theorem and competitive stop for compass-counterfactual/064

[Protocol](SUTURE_TEST.md) · [Registration](../../../../_research/gates/compass-counterfactual/064.plan.json) · [Pre-score bypass](SUTURE_BOUND.md) · [Decision](../../../../_research/gates/compass-counterfactual/064.result.json) · [Moonshot](GROWTH_TEST.md)

**STOP_LOCAL_TUNING.** The Compass achieved optimal mean and worst-case cost on both finite panels. Its entire sequence of payloads and predictions was identical across all routes within each panel. It still earned up to four consecutive, individually verified changes of access. A fixed script can earn any length under this test. The score measures a change in what the observer can guarantee. It gives zero evidence here that the observer generated its next question from a discovery.

## The experiment

The caller assigns binary types to n slots. A transmitter nests them in a hidden fixed order and the caller predicts the closing sequence. The only return is how many closing tokens matched before the receiver rejected the submission, or n for acceptance. The observations go through the restored tape. A wrong close makes all later changes to the submission invisible. Recover the order and repair every subsequent payload without further calibration.

The [native audit](audit_suture.py) used Python JSON decoding on nested arrays and objects, and incremental Expat parsing on two XML element names. It checked the first error against direct comparison on all 1,024 JSON and 4,096 XML pairs of routed words and forecasts. It also forced every earlier possible mismatch and checked the return. The parsers implement one deliberately controlled permutation problem. This is a transfer of the same mathematics between encodings. There is no evidence yet of generalization to an unrelated law.

We supplied the hypothesis class, the scoring rule, the binary action space and a [compiler](suture.py). At each update it generates a payload and a forecast jointly. For a payload the possible routed strings form a binary tree. If the observer predicts zero, the ones become a single failure bucket and the zeros continue. If it predicts one the roles reverse. The compiler minimizes the sum of squared bucket sizes by recursion. The [verifier](suture_verify.py) independently enumerated **every** forecast on every normalized payload at each live node and reversed route storage for all policies. The known-route oracle needs no calibration.

## The discrepancy

| Method | JSON calls / worst | XML calls / worst | Routes with at least two linked changes, JSON / XML |
|---|---|---|---|
| Compass | 480 / 4 | 3,600 / 5 | 14 / 102 |
| Address digits | 480 / 5 | 3,816 / 7 | 12 / 48 |
| Bisect the first unresolved origin | 552 / 6 | 4,086 / 8 | 2 / 22 |
| Blind fixed payload priority with modal prediction | 564 / 5 | 4,272 / 7 | 12 / 252 |
| Adaptive payload with modal prediction | 480 / 4 | 3,600 / 5 | 14 / 102 |

Each method recovered all 120 five-slot routes and all 720 six-slot routes. Each repaired all 49,920 deployment messages correctly. The expected one percent saving was zero. The JSON address arm won the bookkeeping tie by order, and the modal arm matched the live total and worst case on both panels. On XML the blind control earned more than twice as many two-link routes while spending 672 more calls. No sampling interval is needed for the enumerated panels.

### What a link certifies

To guarantee arrival at position j under all surviving routes, a payload must be constant on the possible origins of every position before j. The prediction has to match those constants. Connect all origins that share any such earlier position and take transitive closure. A pair of possible origins at j can receive different bits exactly when they are in different components. Necessity follows by propagating equality. For sufficiency, mark one component and predict its known prefix. The independent test tried every payload and required the same cuts.

A link requires an actual earlier failure, a deeper comparison in the next submission, and the loss of that guaranteed comparison on withholding just the earlier reply. All prior evidence is intact and the replacement question is unrestricted. Removing only the compiled program permits exact replay. Allowing risk also changes the answer. The exact same child question would already have separated its particular two witness routes before the parent answer. What changed was the guarantee over **all** rivals.

### The complete script

Mark only slot n−1, predict zeros throughout, and read the position of the first mismatch. Repeat for n−2 down to 1. The last slot follows by elimination. This takes n−1 questions and no branching. Before scoring, [the argument](SUTURE_BOUND.md) predicted a tie. The [sealed record](suture.holo) allowed a stronger test. The script agrees with **every bit** of every live query. Its answer decoder still uses the evidence.

With k unconstrained slots remaining, no experiment has more than k possible first-error observations. The last unknown bit follows from the preceding ones and the total number of marked slots. A singleton mark on a free slot gives k equal buckets, attaining the smallest possible sum of squares. The last free slot is the lexicographically first informative normalized mark, and all zeros is the first optimal forecast. Its reply leaves every permutation of the remaining k−1 slots possible. This proves the fixed sequence for arbitrary n. The modal forecast can get the final bit right instead of missing there, with identical partitions.

### Why even a necessary chain can be spurious evidence of invention

For six slots, take closing order (5,4,3,2,0,1). The script reports errors at 0,1,2,3,5. Initially the first origin could be anything. Guaranteeing a comparison at position 1 would force the whole payload constant. After the first response the observer knows that slot 5 comes first, so it can guarantee arrival at 1 while testing slot 4. Each of the next three replies has the same effect. The final experiment tests slot 1 against slot 0 at position 4. The predictions never change.

In general the unresolved slots remain freely interchangeable at the unresolved positions. A new link occurs exactly when the marked slot occupied the first remaining position and at least two free slots remain afterward. If it was anywhere later, the first unresolved position still ties every remaining slot together for purposes of any deeper guaranteed comparison. If it came first, the next mark can test the new first unresolved position against another free slot. Restoring uncertainty about the previous answer destroys that guarantee.

Consequently **two routes out of n! attain n−2 consecutive links** for n at least three. The first n−2 marks occur in descending order and the last two slots can occur either way. For uniform routes each successive marked slot has independent uniform rank among k remaining slots. These ranks encode a permutation bijectively. The probability of at least one link is 1−2/n, while the expected number of adjacent link pairs is the sum of 1/(k(k−1)) for k from 4 through n, or 1/3−1/n. Maximum length alone can grow without any increase in adaptive decisions.

| Longest run | 0 | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| JSON routes | 48 | 58 | 12 | 2 | — |
| XML routes | 240 | 378 | 86 | 14 | 2 |

## Could better adaptive planning save calls?

**Worst case, any n.** On an informative first question place a source disagreeing with the first forecast at position zero. Grant its identity for free. Every route of the remaining n−1 slots is possible and later tests reduce to ordinary shorter questions or useless immediate failures. Induction forces n−1 submissions. A constant first question gives no information. The fixed script attains the lower bound.

**Uniform mean, through six slots.** The [independent solver](suture_optimum.py) minimizes total external path length. One response imposes membership constraints on each revealed position separately. Thus the possible routes are precisely the perfect matchings of the surviving graph. Drop impossible edges and forced pairs and rename slots by sorting their column masks. A forced position can be predicted correctly at no cost. Intentionally failing there merges outcomes. These reductions preserve optimal cost, including after arbitrary earlier questions.

For each informative payload, try both continuations at every branch of the answer tree. Charge a fresh optimal decision for the mismatching child, keep traversing the predicted child, and charge one submission per current route. Each visit after a new mismatch has strictly fewer routes. A payload and its complement give the same partitions with complementary guesses. Identical column supports may be exchanged. The [saved optimal trees](suture_optimum.json) were expanded and replayed on every original route. Through four positions a second calculation tried all words, all forecasts and raw route sets without those reductions.

| Slots | Routes | Minimum total calls | Minimum mean |
|---|---:|---:|---:|
| 2 | 2 | 2 | 1 |
| 3 | 6 | 12 | 2 |
| 4 | 24 | 72 | 3 |
| 5 | 120 | 480 | 4 |
| 6 | 720 | 3,600 | 5 |

The calculation visited 321 distinct nonempty reduced states across all sizes in about half a CPU second. The general worst-case theorem alone does not settle the mean beyond six.

## Cost and replay

Gate f9d09ac76, implementation 38db00912, additional falsifier 04cfd940a, [ledger](suture_ledger.json) and [paired observations](suture_pairs.json) 9230aba32. One census plus byte-exact replay. In table order the policies evaluated 1,290 / 16,027, 201 / 1,144, 94 / 541, 353 / 2,130 and 1,290 / 16,027 payloads across shared decision nodes. Native tables have 5,120 entries total. The routed tables store 1,800 and 22,320 entries. A calibration call specifies 2n bits and returns an integer in 0 through n. The software stores one byte per return. The live tree took about 0.013 and 0.153 seconds to compile, modal about 0.007 and 0.089. The fixed shortcut needs no hypothesis table. Total recorded time including controls, tape restoration, grading and sealing was 6.41 seconds wall and 7.65 CPU, peak reported process RSS 388,120 KiB. Replay took 5.95 seconds wall. The deployment and calibration archive occupies 320,600 bytes for the calibration tree and histories. Deployment payloads regenerate from the binary alphabet. No speed claim.

Run beside this report.

```bash
python_bin="$(git rev-parse --show-toplevel)/.venv-linux/bin/python"
"$python_bin" -B -W error audit_suture.py check
"$python_bin" -B -W error suture_optimum.py check
```

## A stronger requirement for the moonshot

At an earlier decision, keep multiple possible replies alive. For each, compute the **set of all next experiments** that preserve the external objective at the remaining budget. Allow equivalent encodings and arbitrary recompilation. If those sets have a common element, one experiment can cover every branch at that cut. Empty intersection certifies that feedback must affect the choice. Repeat along a causal path and test whether the successful continuation itself requires a learned reusable transformation. The latter is a further claim. A fixed branching algorithm can still satisfy the first requirement. This is why [feedback depth](stencil.md), action dependence and invention need distinct measurements.
