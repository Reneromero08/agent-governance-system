# Study 253. Can the Compass price an unfamiliar split prime?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify253.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair

**The blind forecast failed.** The rule from [Study 252](TRANSFER252.md)
bought enough precision for **31 of 76** levels at norm 37. Even a
perfect measurement would fail on 25 levels using that filter. In a
second analysis we changed how the Compass extracts the sum of the two
weights. The same purchases then covered 75 levels, and the conservative
purchases covered all 76. That change came **after** grading. The next
unseen prime must test whether it transfers.

![Guaranteed recovery by extra precision and the cost of each policy](PRECISION253.png)

## What was blind

The 76 numerical Picard levels were familiar. The new quantities were the
ordered weights for $6+i$ and its conjugate, using the direction paired
with the larger norm-five weight first. Simultaneous conjugation remains
invisible. Each centered packet contains 1,535 log magnitudes from the
finite odd sum through radius 68 at angular index 64, real parameter 4
and times $0,0.5,\ldots,767$. No bands were added.

We committed the [plan](PLAN253.md), [simulator](emit253.py) and
[decision rule](predict253.py) at `8ab657219`. The predictor read one
perturbed packet at a time over a pipe. It received no ID, pilot type,
clean sample, other trials or reference. The data-file guard checks
accidental local reads. It does not sandbox arbitrary Python.
[380 decisions](budgets253.json) were frozen at `61b1ea416` before
buying fresh readings. A concurrent Lab commit `eaeff5507` picked up
the staged [forecasts](forecasts253.json) on the shared index. We
verified their exact bytes in Git before starting the independent
reference. The history is intact.

| Sealed record | SHA-256 |
|---|---|
| Decisions | `3d9bb86f05ee0a47f99b78e48287c600ccf8197da0dc1226306a43afa28cdc89` |
| Forecasts | `392b18ae355f4fe044b75269a795fe56f031b032c183ef7e5c44709aef37cd94` |

The primary pilot used deterministic SHAKE256 signs at 9.5 ppm in log
units before centering. Four separate stress pilots used either sign
of the square row or the target sum row. A positive depth $b$ buys
another 1,535 samples, with $1,535b$ extra precision bits and an error
cap of $9.5/2^b$ ppm. Depth zero reuses the pilot. A guarantee at
depth zero must hold on the entire starting cube. The real-valued
error bound permits arbitrary dependence between samples and between
pilot and final errors. Each simulation uses integer ticks of
$10^{-12}$, rounded inward for injected errors. Each policy pays for
its own experiment. We do not price processor time, storage, absolute
baseline digitization or the separate grading instrument as extra bits.

## What the first rule missed

The two norm-five measurements $S,Q$ give $X=\sqrt{2Q-S^2}$. Write
$A=64\arg(2+i)$, $B=64\arg(6+i)$ and $h=\sin(B)/\sin(A)$. Let $H,G$
be the log projections at ratios $37/5$ and $37$. The synthetic
calibration recovers the following decoder.

$$
R=H/h,\quad T=(G+\cos(A)SH)/\cos(B),\quad
(\widehat u,\widehat v)=(T+RX,T-RX)/2 .
$$

The primary rule allocates .018 of the .03 tolerance to measurement
error around the pilot. It assumes .012 covers the difference between
a clean estimate and the reference. The raw rule uses all .03. The
conservative rule transports the .018 allowance over every possible
clean center consistent with the pilot. All three choose the first
feasible depth from 0 through 11 and abstain if none exists.

| Policy on random pilot | Actual passes | Guaranteed passes | Replayed actual | Replayed guarantee | Readings | Extra bits |
|---|---:|---:|---:|---:|---:|---:|
| No reserve | 50 | 12 | 76 | 75 | 122,800 | 15,350 |
| Primary | 51 | 31 | 76 | 75 | 233,320 | 128,940 |
| Conservative | 51 | 32 | 76 | 76 | 233,320 | 138,150 |

The original primary policy passed 31/43 and 20/33 observed pairs,
with 21/43 and 10/33 guaranteed. It matched 19 minimum prices,
overpaid on 12 and failed on 45. All policies made a choice on all
380 pilots. All four stress pilots gave the same 31 primary and 32
conservative guarantees. On replay the negative square pilot reached
76 primary guarantees, the other three 75. All four reached 76 with
the conservative policy. The [original](grades253.json) and
[replay](repair253.json) tables record costs separately for every trial.

Even with zero injected error, 60 original estimates exceeded the .012
reserve, 25 failed .03 and the worst endpoint error reached .168192.
Zero perturbation belongs to every allowed cube. That single admissible
input rules out any uniform precision guarantee on those 25 levels
**for this decoder**. The 12 in their lower-depth field means that all
12 tiers failed. There is no finite minimum to sum across the original
panel. In particular the stored sum of menu lower bounds is not a
purchase recommendation.

## The smallest change we tried

A small error in $G$ moves both weights together. The local projection
cancelled frequencies within $19/768$ of the nominal log frequency. Its
absolute response error across the 154 modeled ratios through 64 was
.198177. The responses at 34.6 and $35.152=(13/5)^3$ alone were
−.068025 and −.049927. We replaced only the $G$ projection with a
weighted fit over all 154 modeled ratios, including the constant.
This lowered the summed response error to about $2\times 10^{-12}$
and the 9.5 ppm noise radius on $G$ from .017379 to .017239.
These are numerical response checks on that dictionary. They give no
bound on omitted frequencies.

[The replay](repair253.py) kept every original purchase, direction
of attack for the pilots and final noise mask. It required no extra
samples. The clean contrast changed by at most two ticks. All 76 clean
estimates now passed, though level 57 still exceeded the empirical
reserve at .015681. Reversing the original primary pair or shifting by
one level passed zero times. Reversing the revised primary pair passed
once, on level 41, where the two reference weights differ by about
.026. A shifted revised pair never passed. **Accurate recovery within
.03 need not identify which orientation generated the data.**

## What precision really cost in this comparison

At fixed depths 0 to 5, the original guarantee counts were
12, 31, 42, 46, 49, 51. The revised counts were 72, 73, 74, 75, 75, 76.
The following table gives the exact minimum **for the revised decoder,
uniform bits within each packet and this noise and reference model**.
It cannot establish an information limit for all observers.

| Level | No reserve | Primary | Conservative | Minimum extra bits per sample |
|---|---:|---:|---:|---:|
| 43 | 1 | 1 | 2 | 1 |
| 48 | 3 | 4 | 4 | 3 |
| 57 | 4 | 4 | 5 | 5 |
| 68 | 2 | 3 | 3 | 2 |
| Remaining 72, summed | 0 | 72 | 76 | 0 |
| Total depth on random pilot | 10 | 84 | 90 | 11 |

A fixed depth of five would spend 583,300 extra bits. The four
necessary refinements total 16,885 extra bits over 122,800 samples.
The conservative random-pilot purchase uses 8.18 times as many extra
bits. The cheapest blind policy is short one bit per reading on
level 57. At depth four, an explicit disturbance forces at least
.032477 error even against the nearest reference endpoint. At depth
five the worst-case enclosure is below .024225. Every positive minimum
has a failing input at the preceding tier and a safe upper bound at
the chosen tier. The smaller error cubes nest inside larger ones.

## What the pilot can save after the repair

After grading we tried a [one-decision switch](switch253.py).
If the raw pilot quotes zero, reuse the pilot. Otherwise take the
conservative quote. No level index or reference enters the switch.
This is a retrospective design using existing tickets. It reduces
138,150 extra bits to **21,490** on the random pilot and recovers
96.2% of the distance to the fixed-reader minimum. The 72 levels
with a zero quote exactly match the 72 needing no refinement. The
other four receive depths 2, 4, 5 and 3 in the table's order.
The original filter still covers only 12 levels with these tickets.

Taking both price ranges for each level, even allowing combinations
that might never co-occur, gives **21,490 to 24,560** extra bits
and 122,800 total readings for every pilot. The endpoints were
observed on the random and negative-square pilots. Every allowed
tier in that range covers both weights on all 76 levels with the
revised filter. [All five replay records](switch253.json) retain
the charges and the stock filter control. FormalGen's two receipts
cover the original and revised filters with the three preregistered
policies. This additional routing check is a separate Python replay.

## How the checks work

* [Independent even equations](cosine253.py) use 192-bit Arb bounds
  and the model assumptions of [Study 252](TRANSFER252.md). The cosine
  coefficients $m,k,s,t$ at $(2,1),(4,3),(6,1),(11,8)$ give
  $s\pm(t-ms)/\sqrt{1+k-m^2}$. A floating fit proposes rows, then
  ball arithmetic bounds residuals, spectral drift and omitted tails.
  Each norm-five gap must overlap the earlier independent enclosure.
  The two reference shards share the archived centers with the observer.
  This is a separate numerical calculation conditional on the Picard
  model. It proves neither existence of a lift nor a claim about
  observed black holes.
* [The final-error check](cube253.py) intersects a square-residual
  enclosure with an independent secant enclosure. It compares the
  full output rectangle to both endpoints for each weight. A miss
  requires an actual signed disturbance replayed through all four
  measurements on the same packet. We never maximize four correlated
  rows independently and treat that as a witness.
* [Pilot envelopes](envelope253.py) bound changes in the joint
  gradient and the nonlinear remainder. [The coverage check](coverage253.py)
  also bounds the original conservative rule from below, because every
  pilot's feasible set contains the nominal center. At level 57 its
  depth-four radius must exceed .018570, forcing depth five or six.
  Across **every** allowed pilot the conservative total depth lies
  between 89 and 92. Coupling these decisions to the revised final
  bounds certifies all 76 under every allowed pilot and final error.
  This is a retrospective property of a fixed combination. It does
  not validate a universal .012 bias bound.
* [Lean](PilotBounds.lean) checks ten conditional algebra and order
  lemmas. [FormalGen](verify253.py) checks two linked equation
  witnesses, three exact rational transfers and two sealed evidence
  records. The separate numerical replay checks the enclosure code
  and panel counts. The receipt checker compares JSON tables after
  decoding numeric depth keys, so key order cannot change the verdict.
* [Two Complementary swarms](delegate253.json) returned three design
  reviews and two independent critiques through OpenCode Go DeepSeek
  v4.1 Flash. They informed the pilot isolation, joint attacks,
  reference controls and minimum-price checks. All decisions and
  acceptance tests were run locally.

## Reproduction and next falsifier

Use the environment from [Study 252](TRANSFER252.md), including
python-flint 0.9.0, Lean 4.35.0 and managed disk Scratch in TMPDIR.
Run from this directory. The cosine inversion takes the longest.

~~~sh
set -eo pipefail
bash ../compass_cpu.sh emit253.py --pilots | bash ../compass_cpu.sh predict253.py --check
for study in emit253 cosine253 grade253 envelope253 repair253 coverage253 verify253 switch253 plot253
do
    bash ../compass_cpu.sh "$study.py" --check
done
bash ../compass_cpu.sh ../../../../../FORMALGEN/cli.py audit ../pilot_precision253 --strict --verify-lean
~~~

The next falsifier is a withheld target at norm 41 on the same
76 levels. Freeze the revised projection and compare its quoted
price to this switch before computing any even answers. A preflight check needs to
price interference from nearby ratios as well as sensitivity to
noise. Any universal claim must also address unmodeled terms.

carrier: catalytic_tape
geometry: relative orientation across Gaussian split primes
tape-native loop: borrow the centered log packet, shift gain, project, undo and verify restoration
repro: bash ../compass_cpu.sh verify253.py --check
hardware dependency: none
