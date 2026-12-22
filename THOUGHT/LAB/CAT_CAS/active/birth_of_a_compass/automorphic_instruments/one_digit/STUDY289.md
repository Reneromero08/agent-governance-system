# Study 289. Does uncertainty belong to the waves or the instrument?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify289.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 separate signal and precision effects on uncertainty masks
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: crossed counterfactual precision profiles on the archived readouts

Research-Gate: diagnostic causal decomposition of the frozen archive, no policy optimization

**Both contribute.** The readings trace where a signal exceeds the instrument's resolution. We found a signal-dependent part even when the instrument's precision was independently reassigned and hidden. Holding the signal fixed while changing the precision profile changed at least one flag for 353 of 362 mixtures. A smaller set of distinctions survived across every tested precision profile and reconstruction.

![Crossed information and the noise-independent split within the tested range](CROSS289.png)

## A distinction that survives

Hold primary 38 fixed. Secondary 59 and secondary 63 share the same signs. In the [two-source model](STUDY287.md), the variance at prime norm 17 equals 0.0099 times the squared difference in the two mean coefficients. Using the full archived singleton intervals, the largest possible variance for 63 is below 0.000220. The smallest for 59 exceeds 0.014528. Every one of the 722 output thresholds lies between 0.000466 and 0.011862.

**Any threshold in that entire range separates them**, even when the two measurements use different thresholds. [Exact inequalities](plot289.py) use rational endpoints before display rounding. In the five reconstructed tables the 17 flag likewise always reads decisive for 59 and inconclusive for 63.

This finding has a boundary of its own. With thresholds below both nonzero signals the flag is always on. Above both it is always off. What persists across the tested range is the ordering and separation of magnitudes. A threshold can make that ordering visible even after the signs have discarded it. A full real-valued observation can already carry the distinction.

## The crossed experiment

[Study 288](STUDY288.md) paired each signal with its own uncertainty widths. That design alone cannot separate them. We froze the [plan](PLAN289.md) at `3724adb9e` and kept the training halt. No weights, policies, live instruments or bands were changed.

* X indexes a 99:1 mixture with a known primary and a hidden secondary. There are 162 cases in the nine-candidate panel and 200 in the ten-candidate panel. K contains the primary and the original signs of its three cross terms. The three variance signs are positive.
* R is a precision profile. We took every directed mixture between levels 0–18 and 19–37. Each of the 722 donors supplies all six half-widths together. Donor levels are disjoint from the 38 test levels. Every donor was paired with every test case. X and R are independent by construction. Each donor index is equally likely.
* For action i let Cᵢ be the midpoint and Rᵢ the half-width of the interval for the covariance residual. The six-bit mask M reports whether |Cᵢ| > Rᵢ. Equality means abstention. Inserting each case's original widths recovered every letter from 288 and all 331 extra distinctions. Holding the signal constant within K erased the wave term. Holding the profile constant erased the reader term.
* The primary intervention exchanges widths at the output. A second intervention translates the donor's 15 widths onto the original three mean and twelve product centers **before** recomputing all six intervals with the same padding. This preserves within-profile dependencies. The remaining views use the [rank-one](STUDY287.md) signal from singleton midpoints or [286's](STUDY286.md) archived prime gas and complex angular means at the same output thresholds.

These exchanges are simulations. A transplanted interval is not a certified enclosure of the recipient wave. Precision may depend on the source in the original inversion. The experiment identifies effects of changing widths in this reporting rule. It cannot assign a physical origin to the widths themselves.

## How much information travels with each?

Within each panel M is a deterministic function of X and R. Because X and R are independent even given K, the mutual information chain rule gives

    H(M | K) = I(X ; M | K) + I(R ; M | K) + I(X ; R | M,K).

The first term is information about the mixture with donor hidden. By symmetry the second measures information about the donor with mixture hidden. The last is the dependence that knowing the mask induces between them. Equivalently, it is the extra information about X gained by revealing R alongside M. The units are bits per six-bit mask in the crossed population. They are not percentages of Study 288's original bits.

| Output-width intervention | Nine candidates | Ten candidates |
|---|---:|---:|
| Signal information | 0.96192 | 0.88875 |
| Profile information | 0.86861 | 0.82015 |
| Interaction | 0.12162 | 0.08487 |
| Total given K | 1.95214 | 1.79377 |
| Signal information with profile known | 1.08354 | 0.97362 |
| Mixtures with changing masks | 158/162 | 195/200 |

Both single-factor explanations fail. Neither the signs nor the archive-specific precision profile alone account for the flags. Every signal estimate here can still contain reconstruction error.

| Reconstruction | Signal bits, nine | Signal bits, ten | Whole masks differing from output-width replay |
|---|---:|---:|---:|
| Residual midpoint | 0.96192 | 0.88875 | 0 |
| Widths exchanged upstream | 0.96634 | 0.89136 | 31,285 |
| Singleton rank-one midpoint | 0.96200 | 0.89286 | 1,654 |
| Gas | 0.96174 | 0.89285 | 1,698 |
| Complex angular | 0.96200 | 0.89286 | 1,654 |

At common thresholds gas and angular estimates give identical masks on 261,312/261,364 comparisons. They share archived mathematical inputs and are not independent physical observations. Exchanging upstream widths changes many individual masks despite similar aggregate information. This is why entropy alone cannot establish transfer.

## Which distinctions actually travel?

Start with the 331 same-sign rival pairs separated by the original masks. They are pairs of secondaries at a fixed primary. Each row below changes what the observer is allowed to know.

| Requirement | Nine | Ten | Total |
|---|---:|---:|---:|
| Originally distinguished | 162 | 169 | 331 |
| Different masks at every common donor, output replay | 72 | 94 | 166 |
| Different at every common donor in each of the five views | 70 | 91 | 161 |
| Disjoint mask sets even with different unknown donors and views | 53 | 78 | 131 |
| Different labels in one consistent rule for the entire catalogue | 20 | 45 | 65 |

In the output replay, 204,861 of 238,982 original pair-by-profile comparisons still split (85.72%). Across all donors even a single failure matters for a guarantee. As a separate check, propagate the original unpadded singleton bounds through the rank-one formula. Count a split only when at least one entry must be on for one rival and off for the other for all allowed singleton values. This suffices on 204,636 comparisons and for 165 original pairs at every donor. It is a sufficient interval test at fixed output thresholds, conditional on the rank-one law.

## A reusable invariant for the Lab

Let U(x) be the set of masks that case x can emit under all five views and all donors. Within a public context K connect cases whose sets overlap. Any deterministic label that is recoverable from K and the mask regardless of the hidden setup must be constant on each connected component. Equal observed masks force equal labels, and equality propagates along paths. Conversely, every observed mask points to just one component. The component index is therefore the finest such label. This argument works for arbitrary finite reports.

**Pairwise separation can fail to produce a global label.** At primary 38, candidates 59 and 65 never share a mask. Candidate 57 can share one with 59 and another with 65. Any rule required to give 57 a single stable label has to merge all three. That is why 131 pairwise guarantees become 65 distinctions under a single consistent labeling rule. Those 65 are pairs, not 65 identified waves. The label entropy beyond K is 0.168 and 0.273 bits in the two panels. It is distinct from the average information obtained with a randomized, hidden profile.

[exchange289.py](exchange289.py) takes arbitrary public keys and a rectangular table of discrete reports. It computes the information balance, the common label and the pair witnesses. This gives [Compass research](../../../../../_refactor/handoffs/COMPASS-20261222002408.md) a way to check which obligations can share a decoder before asking Eigenbuddy to predict an action. A valid next test would derive a genuinely different, independently calibrated enclosure for the same coefficients and check these labels against it. The current donor bank cannot guarantee stability outside its support.

## Evidence and replay

Five tables of 362 × 722 masks contain 1,306,820 six-bit reports. The negative controls include pure signal, pure profile, XOR and a three-case overlap chain. Recomputed information from direct count ratios agrees to 1e-10. A separate graph search reproduces the components. Independent rational evaluation checks the output thresholds, centers and all 261,364 primary masks. The borrowed raw-width slot is restored after each case. No fitting or new acquisition. The finite catalogue does not imply population or infinite-wave guarantees.

From this directory with the repository Python environment and managed disk scratch, run `bash ../compass_cpu.sh SCRIPT --check` for [verify289.py](verify289.py), [audit289.py](audit289.py) and [plot289.py](plot289.py). [Crossed tables](cross289.json) store compressed, base64-encoded row-major bytes. Bits from least significant to most significant correspond to 5, 13, 17, 5×13, 5×17, 13×17. The pair rows contain two panel-local indexes, the original split flag, number of separating common donors, disjoint support and distinct component flags. [Independent audit](audit289.json) also records the cross-view labels and single-bit witnesses.

Carrier: catalytic_tape
Geometry: conditional information in a signal by precision table
Tape-native loop: exchange precision profiles in a borrowed slot and verify restoration
Repro: bash ../compass_cpu.sh verify289.py --check
Hardware dependency: none
