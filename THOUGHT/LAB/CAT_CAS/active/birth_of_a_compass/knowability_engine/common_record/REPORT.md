# E21 · What can you ask after the wave is gone?

Research-Gate: diagnostic theory and frozen arithmetic test. No tuning, promotion or changes to stopped lanes.

[Plan](PLAN.md) · [Proof and error bounds](LAW.md) · [Question audit](verified21.json) · [Packet grades](grades.json) · [Replay](replay.sh)

**The Compass learned a common record for later questions about six fields.** It could discard the individual readings and retain just five numbers. Those numbers answered every promised field split and estimated arbitrary bounded linear combinations of the six field masses. The same record lost the ability to distinguish every pair of modes inside a field on an admissible input. This success and failure have a common cause. The recorder preserves how much of each field contributed, while discarding distinctions between its modes.

![E21 coverage of all 31 splits on each of two panels](common.png)

## One example you can work out by hand

On panel B compare a pure wave from the field with absolute discriminant 3271 against an equal mixture of one mode from each of 3167, 3079, 3319, 3191 and 3119. The true mass vectors are

$$ (0,0,0,0,0,1)\qquad\text{and}\qquad(1/5,1/5,1/5,1/5,1/5,0). $$

The four-coordinate writer sends the last field to the center of the other five. Both packets give **exactly** $(3355443,3355443,3355443,3355443)$ in units of $2^{-24}$ on valid digital inputs. The fifth coordinate distinguishes them. [Replay the collision](witness21.py) with B mode 7 and the equal mixture of modes 0, 1, 2, 3 and 5. These numbers index the shuffled columns starting at zero.

Why can the four-coordinate writer still handle every balanced split? No three-field side can hold all five outer modes. That rival can never satisfy a three-against-three promise opposite the center. In fact, this writer handles every split except the one isolating the center.

Now ask whether B mode 0 or mode 22 arrived. Both belong to field 3167. Given the respective calibration centers as legal input, **both give the same five numbers** $(1,0,0,0,0)$ in physical units. The full observations separate them despite the error allowance. The [counterexample census](witnesses.json) checks this for 965 same-field pairs in A and 1,905 in B. These are explicit ambiguous observations for each pair. Other noisy realizations can produce different rounded outputs.

## What changed from E20

[E20](../entropy/REPORT.md) knew the question before choosing a scalar projection at each critical height. E21 froze the writer before receiving the question file. It knew to expect questions about the six groups. It reused E20's anonymous partition and calibrated critical-line responses of 105 and 147 class-character L-functions. Each panel has its own fitted weights and field order. No new spectrum was sampled. These are mixtures of arithmetic columns with controlled disk errors, with no assumption that a mixture is itself a primitive L-function.

The writer receives the complex response at $s=1/2+it$ for $t=104,103,\ldots,25$. A packet can put arbitrary nonnegative weights summing to one on modes in its allowed support. The nominal disk radius at each site is $2^{-32}\max(1,|F_t|)$. The [arithmetic enclosures](../entropy/LAW.md) include analytic tails. Direct critical-line access and the calibrated dictionary are assumptions.

We supplied the mixture model, affine fitting rule and two compression strategies. The [Compass fit](encoder.py) determined all numerical weights and local directions. A minimum-norm least-squares map sends the augmented 161-entry response of each calibrated mode to its six-entry group indicator. Applying that map to a mixture estimates its six masses. Full column rank on these panels makes such interpolation possible. The forced dimension and the vertex-and-centroid construction came from mathematical analysis. The experiment does not demonstrate autonomous invention of the model class.

* **One scalar per site.** Before any question, choose the direction in the real and imaginary plane that retains most squared coefficient weight in the local block of the fitted map. Keep one rounded projection. Fit a separator to the projected calibration table when the question arrives. Use the same procedure for fixed real, imaginary, random and full controls.
* **Four or five totals across sites.** Let both components enter the running sums at each site before discarding the sample. In the five-coordinate version, compute the sixth mass from normalization. In the four-coordinate version, share the sixth mass equally among the first five and infer one by normalization. The [reader](decode.py) needs just the stored totals, the panel convention and the question.

## What survived

A cut partitions the six fields into two nonempty sides. We count complements once, giving 10 balanced and 21 unbalanced cuts per panel. A promise requires all contributing modes to lie on one side. The ten balanced questions per panel also occurred in E20. The 42 unbalanced questions are new. Counts below require a guarantee for every permitted mixture and error, including ones absent from the test packets.

| Common writer | A of 31 | B of 31 | Balanced of 20 | Unbalanced of 42 | Correct packet answers of 9,016 | Deferred |
|---|---:|---:|---:|---:|---:|---:|
| Real only | 30 | 21 | 15 | 36 | 7,263 | 1,753 |
| Imaginary only | 30 | 21 | 15 | 36 | 7,263 | 1,753 |
| Random axis | 30 | 20 | 14 | 36 | 7,102 | 1,914 |
| Learned local axis | 31 | 29 | 19 | 41 | 8,690 | 326 |
| Four totals | 30 | 30 | 20 | 40 | 8,700 | 316 |
| Five totals | 31 | 31 | 20 | 42 | 9,016 | 0 |
| Full complex | 31 | 31 | 20 | 42 | 9,016 | 0 |

No issued side decision was wrong. A writer defers on an entire cut if any two admissible rivals share a record. A deferral does not imply the particular packet was ambiguous. A packet spanning both sides is outside the promise and never contributes to the side score.

The learned local directions beat the strongest simple scalar control on each panel. They lost **B45 and B045**, masks 48 and 49, even after all 80 sites. Each has a 65-dimensional family of exact positive rivals in the continuous projected response. The rival weights and validated corrections are in [late_bounds.json](late_bounds.json) and [verified21.json](verified21.json). B045 was answerable at 51 sites in E20 when the directions could depend on the question. At E20's first decisive full-complex prefixes the common local directions failed all 20 old questions. This falsifies this particular local recipe. A better common axis design remains possible.

### Questions generated after recording

We recorded each of the 252 individual modes and one positive mixture over all modes of each nonempty subset of fields per panel. This yields 378 packets, including 126 blends. One immutable set of records supported all queries. [Ask](ask.py) used the recording digest to generate 64 signed vectors per panel, with coefficients in $[-1,1]$ at steps of $1/127$. These deterministic questions depend on the public record digest. They are reproducible tests, with no claim of independent random trials.

| Five-coordinate reader | A | B |
|---|---:|---:|
| Packets | 168 | 210 |
| Signed evaluations | 10,752 | 13,440 |
| Worst observed absolute error | $1.008\times10^{-7}$ or less | $1.098\times10^{-7}$ or less |
| Uniform error ceiling, rounded up | $1.055\times10^{-6}$ | $5.331\times10^{-6}$ |
| Outside tolerance $1/8192$ | 0 | 0 |
| Wrong promised answers after cyclic relabeling | 1,900 | 2,576 |

All 24,192 numerical questions used the five totals, including packets mixing both sides. The stronger result is the uniform bound. The error for any signed question is bounded by the sum of the absolute mass errors. The checked bound therefore applies to infinitely many possible future coefficient vectors. Correct binding matters. Deliberately rotating the six field identities spoiled 4,476 of the same 9,016 binary decisions.

## Entropy and the deeper invariant

The useful invariant is **which mixtures can still produce the same record**. A future question is safe exactly when every such set of compatible mixtures has a single answer wherever the promise holds. A binary question then has zero bits of worst-case residual Hartley entropy. One legal shared observation with opposite answers leaves one bit. This is an operational definition with no physical entropy claim.

For a continuous affine writer, a dependence between the images of six field representatives gives two mixtures with opposite signs and the same record. The signs dictate which questions fail. [The dimension proof](LAW.md) gives sharp minima under this model, even with an arbitrary decoder. Four coordinates are necessary and sufficient for every balanced split, five for every split. More generally, with accessible exact masses on an even number $n\ge4$ of fields, the corresponding minima are $n-2$ and $n-1$. This is a statement about real dimensions before final rounding. It leaves nonlinear coding and optimal bit counts open.

The critical-line arithmetic makes the field masses recoverable here. The dimension theorem then follows from convex geometry. It would apply equally to another instrument that delivered those masses accurately. The distinction matters for Primon. Learning which distinctions can be discarded is a step toward a reusable observer. Recovering an unknown infinite Euler product from finite data remains open.

## Cost, chronology and independent checks

* Calibration reused 6,048 grouping and 20,160 complex menu entries from E20, including its CatOS checks. The primary comparison required 30,240 complex packet samples shared across arms. Every design was charged all 80 sites. There was no saving in physical acquisition. The full record has 160 real components. The local designs keep 80 scalars per packet. Projection axes use integer normalization $2^{32}$.
* The affine rows have 56 fractional bits. A stream uses 160 weighted component updates per total plus an intercept. At 26 signed bits per final value with 24 fractional bits the four and five payloads cost 104 and 130 bits. This excludes the shared table, fitted rows, panel convention, packet metadata and exact intermediate arithmetic. The bound on signed running sums reaches 136 bits. Each numerical query needs six weighted terms. The separator comparison took 386 linear programs including controls and early-prefix checks. No timing, hardware or total storage advantage is claimed.
* [Plan](PLAN.md) `ad96643ae` preceded the [recordings](recordings.json) and writer seal `fb451bad2`. The recording hash begins `e254fc7f`. The generator verifies it before creating [questions](questions.json). The [grader](judge21.py) checked the prediction hash `c7e875f0631d` before scoring. The local prediction commit `efa89bd86` completed after scoring while waiting on the shared Git index. The hash and execution order document a local experiment without an external custodian. For replay, all arms including the full response are archived together. Each reader function takes only its own view. The truth file is separate. This is separation by code, with no claim of secure isolation.
* [Integer audit](audit21.py) rechecks every score and rival without trusting the search solver. [FormalGen](kernel.json) checked nine conditional Lean statements. The dimension argument and analytic and numerical bounds have separate proofs and checks. The [digital counterexamples](witness21.py) additionally test the limits of the interpretation without changing the encoder or grader.
* Three Sol reviewers worked on recording, entropy and lower bounds. The AGS graph led to [loss of origin](../../lost_origin/README.md) and [early instrument choice](../../../../../_refactor/handoffs/PRIMONSWARM-20261216011457.md). [KBQA's pre-loss intervention](../../../../../_refactor/handoffs/KBQA-20261226084407.md) motivated checking where information first disappears. [Compass research](../../../../../_refactor/handoffs/COMPASS-20261226085557.md) reinforced the need for the mismatched-identity check. No OpenCode was used.

Run `bash replay.sh` here for the complete local replay. The Lab environment uses NumPy, SciPy, python-flint, system matplotlib and Lean. Set `RECORD_PYTHON` for an equivalent Python. Solver and floating-point versions can affect byte-identical reproduction. The [verified receipts](verified21.json) also permit direct inspection by panel.

**The next question worth asking** is whether a recorder can protect a distinction before it knows the grouping itself. Two incompatible future partitions of these modes would test that directly. For exact mass queries, the rank of the stacked group-indicator rows after removing the common normalization predicts the required affine dimension. This predicts when a new question costs a new coordinate before collecting another measurement.
