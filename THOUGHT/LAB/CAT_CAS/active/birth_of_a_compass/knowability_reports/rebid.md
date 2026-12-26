# Catalytic Scientist XIII · What is a second chance worth?

FRAME: readout
OFF-FRAME: reallocate paid returns after a reversible sender update
CARRIER: catalytic_tape
REPRO: bash rebid.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 use a reply archive to invent and transfer a choice of experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: offline development and fresh native CPU weight corrections, no installed changes

Research-Gate: diagnostic negative result for compass-counterfactual/097. STOP_LOCAL_TUNING.

**The Compass transferred a rule learned from old replies and returned 660 additional tapes under a fixed call budget.** The simpler learned rule returned 666 additional tapes. Four generated interactions improved the training fit but lost six returns on the new senders. Keep this as a failed competitive experiment with a working transfer mechanism.

[Protocol](REBID_TEST.md) and [plan](../../../../_research/gates/compass-counterfactual/097.plan.json) frozen at `0d5c23bf9` · [Result](../../../../_research/gates/compass-counterfactual/097.result.json) · [Gate](rebid_gate.json) · [Learned programs](rebid.holo) · [Receipts](rebid_records.json) · [Independent audit](rebid_audit.json)

## The most useful question was which new work to protect

All methods started with the same 768 paid attempts per sender. They shared the resulting local weight updates. If the controller reopened one failed tape it had to forgo one untouched tape. Each unused first attempt was scored as zero. The all-new control reveals exactly which of those cases would have succeeded.

| Decision rule | Reopened | Recovered | Correct new returns displaced | Net vs all-new | Distinct returns |
|---|---:|---:|---:|---:|---:|
| Fixed-language logistic fit | 1,980 | 1,550 | 884 | +666 | **13,300** |
| **Four generated interactions** | **1,942** | **1,527** | **867** | **+660** | **13,294** |
| Largest normalized margin | 1,681 | 1,358 | 742 | +616 | 13,250 |
| Conditional probability estimate | 1,644 | 1,354 | 754 | +600 | 13,234 |
| Gaussian estimate | 1,517 | 1,266 | 685 | +581 | 13,215 |
| Learn from past successes alone | 2,140 | 1,604 | 1,192 | +412 | 13,046 |
| Roll back final proposals, keep choices | 1,942 | 1,344 | 867 | +243 | 12,877 |
| All untouched jobs | 0 | 0 | 0 | 0 | 12,634 |
| Every eligible retry first | 2,429 | 1,736 | 1,825 | −89 | 12,545 |
| Rotate training labels within roles | 1,425 | 976 | 1,068 | −92 | 12,542 |
| Rotate scores with identical retry count | 1,942 | 1,392 | 1,494 | −102 | 12,532 |
| Earlier signed reflection | 3,011 | 1,141 | 2,251 | −1,110 | 11,524 |

The comparison with a rotated allocation holds the number of retries fixed. Of the **762** extra successes, **135** came from better choices among old failures and **627** from avoiding the loss of correct new returns. In this comparison about 82% of the gain came from the new jobs. The rotation changes both sets together. The split is an accounting identity. The two parts were not independently randomized.

The success-only program recovered 77 more old failures than the full program, yet lost 325 more new returns. A learner rewarded for the number of repairs alone would have preferred it.

In the rollback row the new proposals also change. Its displacement count measures what the selected rows displaced under the same all-new reference. The simple subtraction in the table applies to the other rows. Rollback had a further 234 net losses on retained new rows.

## How an old miss became a practice task

Start with an endpoint X. The canonical receiver C proposes q = C⁻¹(X). The original sender A replies Y = A(q). If Y differs from X the proposal failed. But **q is a verified answer to the new question of inverting Y**. No further sender observation is needed to grade any proposed inverse on this new target.

The [retired bank](weft.holo) preserves the models, and the [096 records](weft_records.json) preserve digests. The verifier reconstructed the exact 14,336 previously paid final questions and replies under the canonical control, then checked their hashes. It supplied the last 1,024 pairs from each capture, 8,192 in total. Of these, 3,174 had been rejected. The learner received their new targets Y and answer labels q, public conditioning, C and the two archived adaptive updates. The scorer never offered the original X, w, sender parameters or row identifiers as features.

There is an exact constraint on these lessons. Since C⁻¹ is injective,

\[
 C^{-1}(Y)=q \iff C^{-1}(Y)=C^{-1}(X) \iff Y=X.
\]

This explains a limitation of success-only training. **It contains no examples where the virtual canonical attempt fails.** Removing rejected lessons changes both sample size and the kinds of decisions represented. The 248-return difference cannot establish a pure causal value per rejected example. [FormalGen verified the conditional argument](RebidLimits.lean) after scoring and the audit confirmed the equality of both failure masks on the archived pairs.

For each old capture the first 204 virtual tasks had already tried C, the next 103 had tried update one, and the other 717 were untouched. The training set retained only untouched jobs or a prior miss with a changed proposed input. These are virtual decisions, with outcomes obtained from equality to q. That yielded 6,323 eligible actions, 5,721 correct under the second model. The success-only control had 3,503 examples. The resulting workload is a training construction. All reported live returns came from new native service calls.

## What the learner built

The [compiler](rebid.py) started with 14 supplied measurements of the attempt history, differences between the three inverses, and the proximity and number of rounding thresholds. It first fit a logistic model. From each prediction residual it chose a product of two standardized registers and refit. Previous products were available in the next step.

| Added register | Selected inputs, after standardization | Training log loss, sum |
|---|---|---:|
| None | Original 14 inputs | 1,383.80 |
| 14 | Distance from C to update two × risk under C | 1,380.05 |
| 15 | Retry indicator × risk under C | 1,378.35 |
| 16 | **Register 14 × register 15** | 1,374.55 |
| 17 | Distance between the two updates × exposed site count under C | 1,373.92 |

The third operation recombined its first two discoveries. That is a genuine dependency in the program. Its usefulness requires a separate intervention. There were 114 wins unique to the expanded allocation and 120 unique to the fixed-language allocation in their head-to-head comparison. The gate compares deletion of all four interactions with the original fit. No individual interaction earned a causal claim.

The [program record](rebid_program.json) includes the selected operands and candidate counts. Each expanded policy examined 508 possible products over four successive choices. [The training and transport code](rebid_lessons.py) stores the entire lineage and carries each 512-byte executable in four 256-byte CAT_CHAT frames. It checks a corrupted frame, restores the borrowed bytes, remounts the V5 program, and freezes it before drawing a new sender.

The experimenter supplied the features, multiplication grammar, label construction, optimizer, budget and weight learner. The Compass selected operands, learned normalizations and coefficients, made case allocations and generated the actual service requests from its local inverses. It transferred one allocation program across senders. The local weights were learned separately on each sender. There is no change to installed models.

## Fresh test and strict decision

The test switched from the archived Euler and even-width analytic senders to ordinary shears (half-width 4, 12 steps) and odd-width analytic shears (half-width 5, eight steps). A short capture has 1,536 tapes, a long one 3,072. Both use a canonical opening of 512 attempts followed by 256 chosen with the blind ranking from [096](weft.md). A failed validation vetoed the second weight update on captures 230097 and 231097. All other updates passed. Keep the old generation when it is actually available. These are untrained CPU model captures under the restricted forward-only handoff.

| Panel | All-new | Expanded | Strongest comparator | Margin | Dependent / reverse |
|---|---:|---:|---|---:|---:|
| Ordinary short | 1,640 | 1,789 | Conditional 1,793 | −4 | 2 / 2 |
| Ordinary long | 3,646 | 3,855 | Conditional 3,875 | −20 | 0 / 0 |
| Odd short | 2,322 | 2,429 | Fixed language 2,434 | −5 | 4 / 2 |
| Odd long | 5,026 | 5,221 | Fixed language 5,220 | +1 | 0 / 0 |

All panels missed the required +6 over their own best alternative and +4 over the causal controls. The two long panels also missed the two required dependent recoveries. That caused the registry's correctness flags. **Every admission was exact.** The two approved local updates, an earlier failure and a recovery missed by both the linear and success-only programs defined a dependent case. Reverse exchanges the learned programs, retaining the success-only exclusion.

**A stronger check found zero of the six robust to both additional tests.** After scoring we asked which of the six wins would disappear both with the selected allocation held fixed and the second update rolled back, and with the actual update retained and the allocation rotated. Five survived rollback. Five survived rotation. No win disappeared under both. The six therefore cannot count as a complete causal chain through those two mechanisms.

For example, ordinary 227097 row 474 changed five coordinates in the proposed original. The expanded policy reopened it and won. The fixed-language and success-only policies omitted it. The first updated inverse would also have recovered it if given the opportunity. In odd 232097 row 359 the second edit mattered, but the rotated allocation also chose the row. The [audit](audit_rebid.py) prints the paired tests.

## The limit with the present proposals

The arithmetic gives a second way to decide where additional effort could pay. Fix the opening and the second model's one proposal per row. Suppose R eligible retries would succeed and F untouched rows would fail. Exchanging one failed new attempt for one successful retry gives one additional return. No allocation can improve by more than either count. Pairing them achieves the bound with perfect knowledge.

\[
  \text{best possible gain for this menu}=\min(R,F).
\]

Here R is directly observable from the all-eligible arm and F from the all-new arm. This is a post-score bound, unavailable to the controller at decision time. [Lean](RebidLimits.lean) checks the arithmetic upper bound. Attainment uses the permission to pair distinct rows freely. A different budget, a new proposal, heterogeneous costs or a joint success constraint changes the argument.

| Capture | Eligible correct retries R | Unsuccessful fresh jobs F | Ceiling | Realized gain |
|---|---:|---:|---:|---:|
| 227097 | 218 | 253 | 218 | 67 |
| 228097 | 176 | 283 | 176 | 82 |
| 229097 | 241 | 827 | 241 | 113 |
| 230097 | 167 | 764 | 167 | 96 |
| 231097 | 215 | 78 | 78 | 56 |
| 232097 | 258 | 61 | 61 | 51 |
| 233097 | 235 | 311 | 235 | 104 |
| 234097 | 226 | 210 | 210 | 91 |
| **Total** | **1,736** | **2,787** | **1,386** | **660** |

On 232097 even an oracle with the same proposals can add only ten returns beyond the learned allocation. On 227097 the gap is 151. The scarce resource changes from a recoverable old request to a new request that can safely be displaced. Summing before taking the minimum would accidentally let one sender use another's budget.

A broader question follows. Can the controller learn a measurement that **predicts which of two competing commitments is wrong**, before deciding which one to execute? A future study needs a new observation or information source and an equal-cost intervention that removes the connection to the contested decision. Deeper products on these captures do not meet the reopening criterion.

## Verification and costs

- 18,432 paid rows per method including all 6,144 opening attempts. The opening returned 3,133 tapes. Twelve methods shared those calls physically and used separate final dispatches, totaling 153,600 live rows. Every final allocation and proposal was sealed before any final reply. Rollback repeats were charged as failures. All other arms rejected repeat proposals.
- Per method 4,718,592 query bytes and 1,327,104 reply bytes, plus 63,488 bytes for the two local weight transmissions across senders. Program transport used another 1,024 bytes per learned policy. The signed repair also required the prior 090 packet. There were 30 shared weight fits. Three expanded policies used five development fits each. The fixed-language control reused the first full-data fit.
- The [cost receipt](rebid_cost.json) gives 66.56 seconds wall, 34.04 seconds CPU and 932.09 MiB peak for the complete scoring harness, including 41.14 seconds wall for lesson replay, training and storage. The archive was 820,928 bytes and service records 1,318,722 bytes. Deterministic replay took 44.79 seconds wall. These totals include shared work. No equal CPU time or speed claim follows from equal paid service calls.
- [Ledger](rebid_ledger.json) · [Runner](rebid_run.py) · [Service and accounting](rebid_lab.py) · [Pre-run proof](Rebid.lean). The independent audit checks the program packets and operand ancestry, old pairs, newly paid inputs and integer trajectories, signed repair, total calls, true originals, endpoints, controls and rejection checks. Full deterministic replay verifies the fitted programs and selections. The audit JSON's `eligible` field records a preliminary count of changed proposals including previously solved rows. Use `diagnostics.eligible` in the service receipts for actual eligibility. The auditor checks that filter and separately verifies the recoverable count against the all-eligible arm.
- Counts apply to these eight senders. Rows on the same sender are correlated. No inference to production, a proof of open-ended invention, or reuse of the spent test as a tuning set is warranted.

From this directory run

```bash
bash rebid.sh replay
bash audit_rebid.sh
```
