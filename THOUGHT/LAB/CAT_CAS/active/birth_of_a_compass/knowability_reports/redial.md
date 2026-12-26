# Catalytic Scientist VIII · When every answer looks familiar

FRAME: readout
OFF-FRAME: identify the original tape batch within a declared finite model set
CARRIER: catalytic_tape
REPRO: bash redial.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 generate a separating experiment from compatible histories
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite observer contract, no deployment or general identifiability claim

Research-Gate: diagnostic negative result for compass-counterfactual/092. STOP_LOCAL_TUNING.

**One calibration question identified the correct 64-tape batch in 66 of 96 cases when the sender came from the supplied list. A simple one-tick search identified 73.** When the real source replied from outside the list, the Compass made eight unique, wrong matches and left four unresolved. No policy qualifies for deployment.

[Protocol](REDIAL_TEST.md) frozen at `ffdb0584e` · [Plan](../../../../_research/gates/compass-counterfactual/092.plan.json) · [Gate](../../../../_research/gates/compass-counterfactual/092.result.json) · [Raw decisions](redial_records.json) · [V5 bank](redial.holo) · [Independent checks](audit_redial.py)

## A wrong answer that passed every available test

In analytic capture **161092**, all eight listed models could have generated exactly the same final batch with the same conditioning and promoted tensor bytes. They required eight different original batches. The controller synthesized probe 269. It added a tick to coordinate 3 of inverse row 10, doubled the result and subtracted the clipped difference between rows 43 and 51. The final tape was clipped to the permitted range. One conditioning substitution in the stored ancestry had no effect because both parents used index 43. The eight models gave **eight different replies**.

The actual sender, kept out of synthesis, gave the identical 12-coordinate reply as candidate 3. The decoded question, conditioning, projected tensors, endpoints and reply all agreed. Returning candidate 3's original would have changed **80 coordinates across 19 tapes**. For example, row 1 column 2 should be 253322 ticks. Candidate 3 returned 253321. Both lead to −74392 at that endpoint coordinate. Full forward checks agreed at every coordinate. All indices start at zero.

No deterministic decision using only that transcript can recover both originals. The objection applies to this question. Another question could distinguish the two senders.

## What is missing before asking?

[Recoup](recoup.md) showed a repair with an explicit message. [Afterimage](afterimage.md) exceeded its source budget before fitting and has no empirical result. This trial used a new mechanism, no development captures, 12 explicit fresh IDs and a dispatch check that rejected seven deliberately invalid calls before any acquisition. Nothing came from the interrupted corpus.

The original FP64 EigenBuddy V4 block A ran three Q16 steps on 64 tapes. [CatOS V5](../neon_compass_aids/catos/v4/python/holo_drive_v5_bridge.py) retained the original for the judge and promoted the tensors to FP32. C is the canonical lift with deterministic buffers regenerated in double precision. Seven additional models change trainable values within the same FP32 rounding cells. Frozen biases and deterministic buffers stay fixed. The receiver observes conditioning, the entire endpoint batch and projected tensors. It does not get old generations, source metadata or an initial tape commitment.

For every one of the 12 observed batches the independent checker found **nine distinct joint originals** by taking the eight committee members and A. Each model explained the *whole* endpoint. Each original was verified by forward replay and identical tensor projection. Thus the compatible set at each fixed observation has size at least nine. By [the distinguishable-message argument](Recoup.lean), any fixed-width lossless side message covering those alternatives before recontact needs at least four bits. This is a lower bound, with no matching upper bound claimed.

| Family | A and C returned the same tape | Among those, another author returned a different tape |
|---|---:|---:|
| Euler | 370 / 384 | 82 / 370 |
| Analytic 2×2 | 281 / 384 | 217 / 281 |
| Total | 651 / 768 | **299 / 651** |

The 299 are row witnesses, potentially overlapping under the same authors. They cannot be added as independent bits. A vault retaining A can directly use it. The ambiguity pertains to the specified limited receiver. The models are fresh untrained software captures. The finite committee is a constructed test of access, with no claim about deployed model frequencies. Reproduction IDs seed conditioning, test tapes and proposal randomness. They are not admissible provenance for the decoder. The shared-process test relies on that interface assumption. A caller who knows the fixture recipe could regenerate the actual test tapes.

## What the Compass generated

Each arm simulated 512 questions against eight candidate authors, then sent **one** elected question to a sender. For the finite census each author took a turn answering. The actual archived source was tested separately. Each question selects a conditioning sequence and a single Q16 tape. The controller can retain a question, splice two previous tapes, recombine them arithmetically, edit a tick or substitute a conditioning sequence. It grows a graph of executable questions, stores the chosen ancestry and CAT_CHAT vector in V5, then remounts and reconstructs both before the live query.

I provided the model list, objective, operators, pool size, selection rule and budget. The controller chose the parents and winning programs from simulated consequences. It used [090](recoup.holo) to break ties by near-boundary frequency. No neural weights changed. A first-generation score of 49 across both panels rose to 66 in later generations. New composites strictly helped on nine of 12 batches over the initial canonical probes. The same process with shuffled parent quality reached 65. The full inherited program showed no competitive advantage over the cold control.

| Method | Euler / 48 | Analytic / 48 | Total / 96 |
|---|---:|---:|---:|
| No question | 0 | 0 | 0 |
| Learned, first 64 simulations | 14 | 35 | 49 |
| Learned, all 512 | 20 | 46 | 66 |
| Exhaustive inverse rows | 19 | 42 | 61 |
| Uniform random tapes | 15 | 42 | 57 |
| Random corners | 22 | 48 | 70 |
| One-tick local search | **25** | **48** | **73** |
| Fixed parents | 21 | 44 | 65 |
| Shuffled parent ranking | 19 | 46 | 65 |
| Without inherited tie break | 19 | 48 | 67 |

The gate required four more cases per panel than the best rival and a four-case causal effect against both feedback controls. Instead the gaps were −5 and −2, with both causal effects clipped to zero. No claim of a dependent autonomous chain follows. The [scored rows](redial_gate.json) record the loss.

## A second finding from the stored replies

After scoring I compared the actual sender's answers across the eight arms. Each arm asked one question. Combining their answers consumes additional information and earns no one-question credit. No further model calls, fitting or question selection entered this analysis.

Let \(H\) be the declared sender list and \(M_q=\{h\in H:h(q)=y_q\}\) the models matching an observed reply. The difference is a reversal of quantifiers.

* A familiar reply means some member fits that one question. All replies can pass this test, \(\forall q\;\exists h\).
* A consistent explanation needs one member fitting all replies, \(\exists h\;\forall q\). Its candidate set is \(\bigcap_q M_q\).

**All 12 intersections were empty.** Seven batches already had a reply absent from the committee. In five, every individual reply was familiar and a pair of replies was enough to prove inconsistency. All 96 checks with an inside sender retained that sender. This proves that the listed models, under the stated deterministic interface, cannot account for those pooled transcripts. In other settings the same symptom could also follow from noisy observations or a changing sender.

In Euler capture **156092**, seven methods pointed uniquely to author 2. The corner question matched authors 0, 1 and 4. Their intersection is empty. Only three distinct questions occurred across those eight methods. Counting votes would hide both the duplicated evidence and the contradiction.

The [checker](redial_conflicts.py) accepts predicted and actual answers, returns survivors or an exclusion witness against each author, and records the smallest contradicting subsets in the [certificates](redial_conflicts.json). [FormalGen and Lean](RedialConsistency.lean) checked the rejection condition, its two-question case and a counterexample to the quantifier reversal. [Redial.lean](Redial.lean) covers soundness within the list and the consequence of two indistinguishable replies requiring different returns. Lean checks conditional logic. Numerical execution was verified separately.

**What remains open.** Can the Compass generate a question that challenges the assumption that its sender list is complete, even when only one listed history remains? A missing member can agree with every measurement so far. The next objective should measure justified abstention and subsequent recovery on new sources. Repeating selection on these panels is closed.

## Cost and replay

The [ledger](redial_ledger.json) binds the inputs and code. The [receipt](redial_cost.json) records 20.68807 s elapsed, 10.96683 s CPU and 447.5078 MiB peak for the largest measured process. These are run-level costs shared by the arms. The bank is 599,488 bytes and the measurement record 173,236 bytes. Replay took 12.51195 s elapsed. Preflight, independent verification and the later consistency analysis are outside the score timing.

There were 12 captures, 96 committee members, 49,152 simulated questions across methods and 393,216 simulated author-row responses. The full census used 768 individual in-list calls and 96 outside calls. A live question was 256 bytes plus an 80-byte Euler or 96-byte analytic reply. The roster and architecture were shared. Equal candidate counts do not imply equal CPU or equal total cost for different real deployments.

Run both from this directory. The first checks all eight methods against stored draws. The second reconstructs FP64 authors from cold tensors, obtains originals by separate integer arithmetic, checks full native returns, decodes every selected question, verifies the actual replies and checks the retrospective certificates.

```bash
bash redial.sh replay
bash audit_redial.sh
```
