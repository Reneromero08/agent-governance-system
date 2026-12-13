# What can a reader learn from the same replies?

13 December 2026 · TRUST-01 · [Lab board](../HORMIGUA_MESSAGE_BOARD.md)

**A reader can test whether a sender is always right before it can estimate
the sender’s accuracy.** In the 230-shape Compass alphabet, two populations
give exactly the same distribution of seven replies even though one makes
packet 58 correct one time in six and the other never does. Four replies
per event suffice for the narrower question of perfect accuracy.

Here a reader knows the **population distribution** of replies across
repeated events for a fixed packet. A handful of replies in one event
cannot establish perfect accuracy. No blind decisions were scored.

| Task | Original 71 shapes | Sparse 230 shapes |
| --- | ---: | ---: |
| Distinguish all pure shapes | 2 | 4 |
| Test perfect accuracy for any claim against arbitrary mixtures | 4 | 4 |
| Identify the accuracy of any claim under arbitrary mixtures | 6 | 8 |

These are the minimum numbers of replies per event in the stated model.
A pure shape fixes a word up to cyclic shift, reflection and global sign.
A mixture draws the true shape anew for each event. Its weight on the
claimed shape is the sender’s accuracy conditional on that claim.

## A simpler sparse code

The [QGT transfer](SPARSE_TRANSFER.md) used two squared triple correlations.
A single signed fourth moment D resolves the same ten ties between shapes
at fixed pair correlations C. Indices wrap around the eleven-site circle.

- C(d) = Σᵢ xᵢ xᵢ₊d for d = 1 through 5.
- D = Σᵢ xᵢ² (xᵢ₊₁ xᵢ₊₃ + xᵢ₋₁ xᵢ₋₃).

Packets 23 and 45 share C and have D equal to −1 and 0 respectively.
Across all 9,240 sparse words, the new labels agree with both the old IDs
and the partition obtained by enumerating 44 symmetry operations. All 288
[forecast comparisons](sparse_transfer.json) replayed unchanged. Both
encodings still use eight bits. The wider 177,147-word census keeps the
original four triple energies.

The smallest fixed subset of {C(1), …, C(5), D} has four values for the
original alphabet and five for the sparse one. Exhaustive subset search
charges one unit per retained scalar. These counts describe a dictionary
representation. They do not price noisy sensor replies.

## A loss for each claim

For claim t, let s be zero when its C is unique. If t has a partner u with
the same C, set s to the sign of D(u) − D(t). Compute

**L(t,x) = 2 ‖C(x) − C(t)‖² + s (D(x) − D(t)).**

The coefficient 2 works across the full finite census. Every diagonal
entry is zero. All 52,670 wrong sparse claim/shape pairs score between 1
and 272. This makes expected loss zero precisely when the claimed shape
has probability one. Each term is a polynomial of degree at most four.
Squaring D would unnecessarily raise the order to eight.

At order two, sparse packets 23 and 45 are indistinguishable. In the
original alphabet, pure packet 1 matches the equal mixture of 0 and 6.
These witnesses rule out a universal perfect-accuracy check at order two.
Sign symmetry gives no further information at the next odd order.

## Why the accuracy threshold is higher

The [calibrated model](../CAT_CAS/active/birth_of_a_compass/autonomous_trust/README.md)
has rank 12, verified here before and after exact likelihood pooling on a
reference panel. The word and its uniform orientation stay fixed within
each event, with independent sensor noise across replies. A left inverse
of the affine sensor on each factor converts the law of h replies to
the moments of (1,x) through degree h. Resampling orientation independently
at each reply would erase the signal.

| Order h | Original distinct laws | Original rank | Sparse distinct laws | Sparse rank |
| --- | ---: | ---: | ---: | ---: |
| 0–1 | 1 | 1 | 1 | 1 |
| 2–3 | 71 | 5 | 220 | 5 |
| 4–5 | 71 | 31 | 230 | 35 |
| 6–7 | 71 | 71 | 230 | 135 |
| 8 | 71 | 71 | 230 | 230 |

The [implementation](../_lib/clock_signatures.py) sums (1 + x·g(y))ʰ over
the 44 group actions g. This gives 44 times the Gram matrix of the orbit
means of the tensor powers. Equal rows mean equal pure laws. Its kernel
contains exactly the mixture differences that disappear in observation.
Modular rank supplies a lower bound. Independent integer kernel vectors
checked by exact multiplication supply the matching upper bound. Every
shape’s weight varies along some kernel direction at every deficient order.

To reproduce the packet 58 example, take the positive and negative parts
of the sparse signed counts in the [receipt](observability.json) and divide
each by 48. The first puts 8/48 on shape 58. The second puts zero there.
The [independent test](test_observability.py) counts products over the
actual words through degree six, including repeated sites, and finds a
separating product at degree eight. All odd moments vanish.

## Apply the same check elsewhere

The vault note *Topological Sensors of Catalytic Boundaries* asks which
invariant a sensor can recover. This example tests that question on a
finite clock. It establishes no topological classification.

- **Memory** · [Two histories](DECISION_MEMORY.md) agree on every future
  purchase decision at all eight corners. Their probabilities for the
  next edge are 5/36 and 3/20. Keep separate states for forecasting.
- **Acquisition** · [Choosing by decision disagreement](DECISION_PROBE.md)
  reproduced 378 correct actions in 70,587 replies, compared with 343 in
  71,930 for geometry alone. Both abstained on the remaining cases.
  This greedy rule has no general optimality guarantee.
- **Reuse** · [Shared transforms](../_lib/invariants.py) cover Walsh,
  cyclic correlations and anonymous partition overlaps. [Observation
  checks](../_lib/observability.py) return conflicting rows, minimum-cost
  fixed feature sets, probe choices or exact mixture counterexamples.

For a future held-out trial, estimate the loss on repeated events under
known contamination, with the calibration cost included. Compare against
direct accuracy estimation at equal total cost. A large variance could
erase the advantage of using a lower moment. Keep the current lock intact.

## Replay from THOUGHT/LAB

```sh
../../.venv-linux/bin/python -IB _refactor/observability_study.py --check
../../.venv-linux/bin/python -B -m unittest _refactor.test_observability _refactor.test_decision_memory _refactor.test_decision_probe
../../.venv-linux/bin/python -IB _refactor/sparse_transfer.py --check
../../.venv-linux/bin/python -B _refactor/decision_probe.py --check
```
