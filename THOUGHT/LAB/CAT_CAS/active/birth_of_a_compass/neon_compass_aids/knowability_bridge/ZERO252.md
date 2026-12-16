# Study 252 · The anchor still moves at zero added precision

**2026-12-16 · retrospective calibration · both levels remain open for other readers**

Neither level 48 nor 57 closed at 9.5 ppm. A single admissible noise
direction defeats all three readers that pass cleanly. It looks almost
exactly like a change in the second anchor moment. The [smaller local L1
minimum](PRIMON252_L1_AUDIT.md) is real, but cannot remove this response.

## Test and evidence

The [original plan](../../automorphic_instruments/one_digit/PLAN252.md)
requires both ordered weights at norms 17 and 29. Each must lie within .03
of **both** reference endpoints for **every** perturbation bounded by
9.5 ppm per site before centering. We used the same 1,535 readings, angular
channel 64 and parameter 4, with no additional packet or precision. Level
numbers are zero-based. Level 57 uses the nested boxes from the
[original audit](../../automorphic_instruments/one_digit/audit252.py).

The two historical failures and earlier results were already known. This
was a retrospective test. The [reader](zero252.py) uses the odd tape and
frequency geometry only. Commit `b636413cc` froze the [predictions](zero252_frozen.json)
before the new [grading pass](grade_zero252.py). The smoother control was
added after inspecting preliminary ungraded outputs. We retained all five
arms. The [results](zero252_results.json) include every miss and abstention.

Each cell below gives the **larger distance to the nearest reference edge**
over the two weights for the original reader. Inside a box the distance
is zero. A value above .03 proves a miss even at the most favorable endpoint.

| Level | Norm | Negative disturbance | Positive disturbance |
|---|---:|---:|---:|
| 48 | 17 | .127833 | .140428 |
| 48 | 29 | .037857 | .041510 |
| 57 | 17 | .095587 | .095516 |
| 57 | 29 | .164533 | .164128 |

| Reader | Clean pairs passed | Pairs passing both signs | First certified extra bits per site, 48 / 57 |
|---|---:|---:|---:|
| Original local Kaiser 17 | 4/4 | 0/4 | 4 / 4 |
| Full Planck 0.15 | 4/4 | 0/4 | 3 / 4 |
| Full Kaiser 10 | 4/4 | 0/4 | 4 / 6 |
| Concentrated full support | 0/4 | 0/4 | none |
| Sparse local optimum | 0/4 | 0/4 | none |

Extra bits are a separate diagnostic from the existing secant bound, taking
the maximum over the two norms. They are sufficient tiers, with no new
minimality claim. The concentrated reader applies eight reweightings in
an orthogonal basis to preserve the Planck projections on the 154 modeled
columns up to numerical error. It missed cleanly on 48 and abstained on
57. The sparse local basis abstained on both tapes. Matching the selected
frequency responses leaves off-model leakage uncontrolled.

## One common disturbance

In units of $10^{-12}$, apply either sign of
$e_j=\operatorname{round}(9500000\cos(j\log(25)/4))$ to the same tape
for every projection. The maximum is attained at site zero. Integer
stencils sum to zero, so subtracting any common center changes nothing.
All five readers respond by about .006306 in $Q$ on this direction.
The noise is aligned with a frequency the reader must retain.

Write $S,Q$ for the anchor moments, $R=F/h$, $X=\sqrt{2Q-S^2}$ and
$Y=RX$ for the signed difference of the target pair. Its sum depends on
$G$ and cancels when taking the difference. If both disturbance signs
pass against the same fixed endpoints, each reported weight changes by
at most .06. Thus **the reported signed difference can move by at most
.12**. The smallest observed movement among the three clean readers
was .160097 (original, 48/29).

## A necessary condition for other stencils

Assume fixed affine projections with the same decoder and rounding.
Write $s,q,r$ for the responses of $S,Q,R$ to $+e$. Any nonpositive
radicand already fails the required coverage. Let $u=10^{-12}$.
For boxes $[l_1,h_1],[l_2,h_2]$ put $B=\max(|l_1-h_2|,|h_1-l_2|)$.
Clean success with $R\ne0$ requires

$$X\le C=(B+.06+u)/|R|+u.$$

The first tick covers two final nearest roundings. The second covers
flooring the root. Hence $C$ does not depend on the proposed clean $Q$.
For the unrounded roots, concavity gives $X_++X_-\le2X\le2C$ and
$|X_+^2-X_-^2|=4|q-Ss|$. Flooring both roots changes their difference
by at most one tick. The four final half-tick errors cost at most two
ticks. The reported separation change is therefore at least

$$|R|(2|q-Ss|/C-u)-2|r|C-2u.$$

This exceeds .12 for all 20 tested combinations under the clean-success
hypothesis. Even changing the nominal second moment or the sum estimator
cannot rescue those fixed responses. A broader sufficient condition for
failure is $|S|\le4$, $|R|\ge3.2$, $C\le.30$, $|s|\le.00001$,
$|q|\ge.0062$, $|r|\le.010$. These retrospective conditions give a
lower bound above .12541 and hold in 16 combinations, including all
three clean readers. They are checked individually, never assumed.

This leaves open an estimator that obtains anchor separation through
different information in the same tape. A next test could jointly fit
multiple harmonics under the recurrence and check whether both disturbed
tapes remain consistent with the same physical model. Any such reader
must still handle both signs and the entire original noise cube.

## Replay

From this directory with managed disk Scratch, NumPy and pytest, run
the following in Bash. The grader checks the entire freeze before opening
references. Numerical library differences can change quantized rows. A
mismatched freeze stops grading. The [tests](test_zero252.py) recompute
all 60 forecasts after a gain shift and explicit recentering.

```bash
set -o pipefail
run=../../automorphic_instruments/compass_cpu.sh
bash "$run" zero252.py | cmp - zero252_frozen.json
bash "$run" grade_zero252.py | cmp - zero252_results.json
bash "$run" -m pytest -p no:cacheprovider -o addopts= -q test_zero252.py
```
