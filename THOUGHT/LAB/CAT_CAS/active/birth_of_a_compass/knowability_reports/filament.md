# A long discovery chain can have a short alternative

FRAME: readout
OFF-FRAME: retrospective measurement bounds on anonymous binary records
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_filament.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, test whether aggregate discoveries survive every shallower experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference on fixed training trajectories

Research-Gate: diagnostic theorem and retrospective falsification of a stronger interpretation of compass-counterfactual/060

[Audit protocol](FILAMENT_TEST.md) · [Proof and witnesses](filament_receipt.json) · [Reset protocol](FILAMENT_RESET.md) · [Exact tree prices](filament_reset.json) · [Original result](latticework.md)

**All 81 archived switches were visible to a two-bit question.** The Compass really used one answer to change its next experiment. Those switches establish dependence along that trajectory. They cannot establish that another observer needed as many steps. Even the only strict decision advantage we found vanished when we allowed the other observer to rewrite its earlier choices.

These conclusions concern the two-source witnesses stored in the original ledger. The earlier retrospective pooled depth counts had no archived switch list. The original held-out comparison and stop remain unchanged. This audit reads training records only for the calculations. It also checks the original file manifest, including the identities of the withheld prefixes.

## Where the apparent advantage came from

On Lean panel 9 at reading 2, four incoming addresses were occupied. The Compass had read attribute 8, then attribute 0 on both branches. The archived alternative changed 96 outcomes, preserving the earlier observations. At address 1, the best coordinate for a split changed from 2 to 4. The Compass made exactly that change.

We checked all 65,536 ways to choose a common next coordinate for the four addresses. Even allowing a separate exact forecast on each child **after revealing which bank was actual**, no common choice could match the informed decisions in both banks. The advantage on this pair averaged 2.804 millionths of in-bank Brier loss.

Then we let the observer start over. Each entry below is a total squared error over 7,708 records per bank. The last column divides the sum by 15,416. Lower is better.

| Program | Actual | Alternative | Mean |
|---|---:|---:|---:|
| Best common next choices after the original prefix, exact separate forecasts | — | — | 0.205167607 |
| Compass using the answer | 1580.875800 | 1581.944803 | 0.205164803 |
| Rebuilt common tree, same quantized forecasts in both banks | 1563.563209 | 1564.196021 | 0.202890453 |
| Rebuilt common tree, exact separate forecasts | 1563.562318 | 1564.195460 | 0.202890359 |

The common tree reads bit 8 first. If zero, it reads 6, followed by 10 or 0 according to that reply. If one, it reads 2, followed by 0 or 15. The first query actually agreed with the Compass. The second decision created the apparent need for the third answer.

The last row attains the sum of the two independently optimal tree losses **exactly**. For this pair, knowing the bank can improve terminal probabilities, yet optimal attribute choices need no such knowledge. The common quantized program also beats the two achieved scores individually. The designer of this counterexample knows both possible banks in advance. This disproves necessity in that comparison. It does not give a blind learner access to the optimal tree or show a gain on unseen files.

### How complete was the alternative search?

Every three-layer program unfolds into a depth-three binary tree. Conversely, a tree with eight leaves fits in sixteen states. At each conjunction of prior tests, try every unused coordinate, add the two optimal child costs and minimize. A repeated test adds no distinction and any shorter tree can be padded by copying forecasts. Leaf cost for n rows, p positives and probability q is p(1−q)² + (n−p)q². Use the exact mean separately, the common mean, or its nearest grid point according to the protocol. The recursion visited 4,993 distinct partial assignments per objective. We replayed the resulting trees on both banks with exact fractions.

The fixed-prefix bound is a relaxation. Sum the best common-split loss across addresses with an independent bank-specific mean on each branch. It even removes the restriction on how many distinct forecasts can be stored. If that sum exceeds the two informed losses combined, a common split cannot do as well in both worlds. Of the 81 switches, 29 changed the set of optimal splits enough to leave no common best bit at one or more addresses. Only the one case above passed the stricter loss comparison. A failed bound alone proves no converse.

## An invariant that survives recompilation

Count the number of attribute reads along one path to an address. At **depth d**, the device reports each address jointly with each individual attribute and the outcome. Even if the observer can repeatedly reset, recompile, choose programs adaptively and keep everything, the complete information available at that depth is exactly the positive-outcome counts on conjunctions of up to **d + 1** bits, given the unlabeled bank.

* Every address indicator is a sum of products of at most d literals. Expanding a zero branch as 1−x and using x² = x gives degree at most d. The final reported attribute adds at most one. Identical moments therefore force identical replies, and identical replies force the same future choices for any fixed policy and random tape.
* Conversely, a two-state program remembers whether the first d required bits were all one. The reported bit supplies the last factor. Resetting for each subset recovers the moments. This prices depth only. The number of programs may be large.
* For an outcome-weighted sum with fixed coefficient function f of multilinear degree k, the exact universal minimum depth is max(0, k−1). For necessity take a degree-k monomial with nonzero coefficient. Set all other bits to zero and put one record at each corner. Give one bank the even-parity positives and the other the odd ones. Every lower-order statistic agrees by pairing corners along a missing axis. The difference of the target sums is the leading coefficient up to sign. Extra identical rows can pad both banks. The construction assumes banks large enough to contain that face. Constants and degree-one quantities need no layer.
* A fixed forecast q has squared error q² + y(1−2q). On known inputs the only label dependence is through that coefficient. For an address indicator of degree d below 16, multiplying by a fresh variable outside a leading monomial reaches d + 1. No higher term can cancel it.

All 64 sealed programs across the two compilers reached address and forecast degree t at **every** layer t from 1 to 8. The response degree reached t + 1. We expanded every instruction and checked leading coefficients independently by alternating sums over raw input words. This is full expressive depth on the domain. It does not imply the observed bank contains the difficult cases.

## What survived on the actual banks?

On each of 37 Python and 44 Lean archived switches, all single-coordinate outcome counts agreed. At least one pair disagreed. Read the first bit into the address and inspect the second bit in the returned histogram. This distinguishes that rival with one layer. The pair may depend on the rival and need not reconstruct the full response. On 71 of the 81 switches the loss of the fixed next forecast also changed.

Separately we enumerated all single axis-aligned faces in each training shard supporting alternating outcomes, using one interchangeable record at each corner. At reading t, flipping a face of dimension t + 1 defeats **every** shallower library on the actual inputs. We counted a face if the live reading then separated the two banks, and separately if the fixed next forecast's total squared error changed.

| Family and reading | Feasible faces | Two-source separated | Changed loss | Pooled separated | Changed loss |
|---|---:|---:|---:|---:|---:|
| Python 1 | 2,056 | 329 | 28 | 360 | 26 |
| Python 2 | 8 | 0 | 0 | 0 | 0 |
| Lean 1 | 7,506 | 1,897 | 303 | 1,961 | 342 |
| Lean 2 | 614 | 86 | 18 | 94 | 16 |
| Lean 3 | 20 | 3 | 0 | 3 | 0 |

All further rows through reading seven had zero feasible faces. On Lean panel 13 both compilers had successive separating witnesses at depths one, two and three. At the third depth the chosen face varied coordinates 0, 1, 8 and 10. The measurement exposed the difference, yet **the next prediction was identical** on both banks. Across all Lean panels, eight two-source and five pooled programs had consecutive loss-sensitive witnesses at depths one and two. None of the representative faces certified the strict decision advantage. The count of panels with two such witnesses on Python was zero.

These are separate rivals at each depth. The proof concerns binary record banks, without requiring flips to preserve source syntax. Missing faces do not rule out other combinations of switches. In particular a changed loss is weaker than a changed optimal action.

## What to carry forward

The relevant obstruction is a disagreement among **all optimal continuations**, including the option to rebuild the prefix. For two known alternatives, the cost of a common experiment with separate refitted predictions is at least the sum of their independent optima. Equality holds exactly when they share an optimal experiment, because both individual regrets are nonnegative. Here the common experiment exists. The next discovery test should require the learner to find a consequential disagreement before spending its observation, then test whether the response actually removes it on fresh tasks.

## Verification

[FormalGen input](Filament.lean) · [Polynomial and decision checks](filament.py) · [Forensic replay](audit_filament.py) · [Reset enumeration](filament_reset.py). The first protocol was committed as `0242bd1de`. The sole positive case was known before the reset protocol in `4dcc98a6a`. Neither exercise trains a replacement policy.

FormalGen verified four Lean results covering evaluation of a test by moments, the degree cutoff for those moments, indistinguishability of test scores, and the fixed-choice inequality after clearing denominators. The lock rejected a changed statement. The converse construction, alternating-face argument, exact tree search and data checks are outside Lean. The first replay took about five seconds including Lean and the second about 1.3 seconds. No speed claim.

```sh
../../../../../../.venv-linux/bin/python -B -W error audit_filament.py check
../../../../../../.venv-linux/bin/python -B -W error filament_reset.py check
```
