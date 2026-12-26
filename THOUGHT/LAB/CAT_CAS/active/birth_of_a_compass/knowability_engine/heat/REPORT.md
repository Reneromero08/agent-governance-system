# The cost of recognizing one field from the gas alone

**Knowability Engine E12 · 26 December 2026 UTC**

Research-Gate: diagnostic theorem, one bounded falsification and independent checks. No optimization or promotion.

[Protocol](PLAN.md) · [Argument](LAW.md) · [Anonymous readings](observed.json) · [Decisions](decisions.json) · [Grading](audit.json) · [Independent implementation](independent.py) · [Circle evidence](circle.json) · [FormalGen](kernel.json) · [Replay](replay.sh)

**The continuation oracle can be removed for a bounded band.** With all occupied discriminant magnitudes promised between 4,096 and 8,192, the Compass built a rational measurement from ordinary coefficients. At 4,643 the measurement cancels every allowed mode in the target field exactly and has positive response to every mode from every other field in the band. At 8,171 the reader abstained. We found two legal targets that prove why its chosen correction inputs were insufficient.

![The first heat sum agrees for the two rival pairs. The second changes by 2693.1 and 276.2 parts per million. Exact correction succeeds on the left and stops at rank nine on the right.](heat.png)

## What the observer was asked to do

[E11](../adaptive/REPORT.md) used values of the continued function at negative real sites. Here the input is an ordinary coefficient sequence of a positive mixture of ideal-class L-functions. Two weighted sums of the **same** coefficients carry information about the reciprocal thermal scale by Poisson summation. The reader does not get a list of possible fields, any donor labels, the field of the signal or per-mode answers. It knows the band, class of series and the operator relating temperatures. The promise on the band applies to every contributor. It is stronger than a bound on a common-field candidate.

The decision is whether every contributing mode belongs to a single field. It is possible for many characters of that field to contribute. The task also differs from selecting between two known signals. A cheap coefficient comparison can distinguish two specified examples without excluding another explanation.

Commit `6775b3d7b` froze the study before signal evaluation. We used the first and last of ten eligible triples of prime magnitudes. We formed each field packet from its principal partial series minus one other partial series. Character orthogonality makes these normalized positive mixtures of nonreal modes at these prime discriminants. Each exterior signal is a positive rational blend of its two donors. The blend weights were chosen to make the first digital heat sum **identical** to the middle field's sum. They remained fixed for every subsequent measurement. The tiny challenge replaces just $2^{-384}$ of the middle signal with this same blend.

| Middle field | Donor magnitudes | Lower donor mass | First different coefficient | First sum | Second sum, relative change |
|---:|---|---:|---:|---|---:|
| 4,643 | 4,639 and 4,651 | 0.678031 | 31 | Identical | +2,693.1 ppm |
| 8,171 | 8,167 and 8,179 | 0.670174 | 45 | Identical | +276.2 ppm |

The amplitude and shape of the first sum nominated the correct middle candidate for **all six** packets, including both complete substitutions. This makes the pilot an accurate guide to which hypothesis to challenge and a poor final decision rule.

## The useful distinction between detecting and certifying

The uncorrected two-heat score already detects both complete swaps when interpreted with its error bound. It leaves the much smaller changes unresolved. In exact arithmetic it gives a small **nonzero** response even on both genuine single-field inputs. An exact-zero threshold on this approximate instrument rejects those inputs incorrectly.

To repair this, the Engine builds the candidate's integer lattice-count matrix. It finds coefficient positions that span the residuals it needs to cancel and solves the calibration equations over the rationals. It then verifies that even the worst possible effect of that correction on a foreign mode costs less than the analytically derived separation margin.

| Input | Uncorrected score | Exact reader | Audit result |
|---|---:|---|---|
| 4,643 alone | $4.81\times10^{-57}$ | One field | Corrected score exactly 0 |
| 4,643 fully replaced | 0.00269310 | Foreign support | Positive score |
| 4,643 with tiny replacement | $4.81\times10^{-57}$ | Foreign support | Corrected score $6.83\times10^{-119}$ |
| 8,171 alone | $-1.70\times10^{-72}$ | Abstained | No correction from the permitted inputs |
| 8,171 fully replaced | 0.000276213 | Abstained | The simpler tolerance check already detects this swap |
| 8,171 with tiny replacement | $-1.70\times10^{-72}$ | Abstained | Unresolved |

At 4,643 the Engine selected coefficient addresses **1, 3, 9, 17, 23 and 27**. The matrix determinant was 1. The signed measurement produced zero on six independent class differences spanning the target modes. Its certified margin for a unit foreign contribution is at least $2^{-18}-160\cdot2^{-104}$. The response to a positive sum is bounded below by that margin times its total foreign mass.

At 8,171 the rank was 9 out of 10. The culprit is the pair
$$15x^2+7xy+137y^2,\qquad15x^2+13xy+139y^2.$$
They agree at **every** integer coordinate pair whenever either represents a value through 136. Only the first represents 137. The two corresponding target packets require different corrections with a gap of about $8.10\times10^{-74}$. A controller limited to their first 128 coefficients cannot tell which correction to use, even with arbitrary computation. This is a precise obstruction to repairing this measurement from this short view. We did not reopen the menu at 137 or rescore the abstentions.

**The deeper invariant.** A correction can be computed from a view exactly when its required value is constant among all explanations that have that view. Equivalently, for linear measurements the lost directions must also be invisible to the correction. The 8,171 obstruction shows how a tiny discarded direction can matter even though it makes no visible difference to a coarse decision.

## General deduction and boundaries

The [mathematical argument](LAW.md) first shows that the curve traced by two leading heat terms has a supporting tangent. Contributions on **both** sides of the candidate pay a penalty of the same sign. The actual higher terms are bounded separately for each scale, since a global absolute error would swamp small signals. Taking a suitable difference of the same mixture at two further temperatures cancels all on-target terms in the infinite model.

A finite approximation still has a residual. A new argument uses its own coefficient representation to show that the residual belongs to the span of the full prefix. Therefore one can choose independent columns and repair exactly even if the prefix matrix is deficient in rank. A determinant bound controls how much the repair can change off-target responses. This gives an argument for a **sufficient prefix length** $O(U^{3/2}(\log U)^3)$ throughout a promised band $[U/2,U]$, with exact coefficients and no minimum mass. The statement is independent of the small calibration cap and is offered for mathematical review. It is not a bound on runtime, numerical precision or the shortest feasible prefix.

The family is narrow. There is no claim here for unbounded discriminants, arbitrary automorphic representations, negative mixture weights, a finite Euler product, or direct measurements of astrophysical singularities. This does not contradict E11's unbounded-field obstruction. No priority or independent publication claim is made.

## What it cost

* **Coefficient access.** Two linear sums reach norm 2,097,152. The adapter also supplies the first 128 coefficients, reused for cold sums and calibration. This is a packet of 130 exact scalars derived from a long prefix. It is not a two-coefficient experiment. The hot sums use 320-bit fractional kernel weights and form a linear observation even when the coefficients are rational.
* **Source work.** The three packets in each triple had 380,005 and 288,460 nonzero coefficient entries in total respectively. The source also enumerated 580,156 and 437,184 positive half-lattice representatives for an independent path. It reused linearity to build the mixtures. The working release uses rational numerators up to 928 bits and denominators up to 672 bits. The [source and key](key.json) document the deliberately adversarial construction.
* **Calibration work.** The first successful target calibration evaluated 676,858 half-lattice representatives across seven forms, solving a six-dimensional rational system. Calibration was cached at a given candidate. At the other target the reader stopped after the rank check. The independent audit subsequently evaluated all ten differences. No inference speedup is claimed.
* **Simple alternatives.** With both templates known, the first differing coefficient at 31 or 45 was far cheaper. Prime 5 failed on both. A test designed only for the two full replacements should use the simpler bounded-error score before paying for exact calibration. The freeze exposed this avoidable cost. The exact intervention earns its keep on distinctions much smaller than the finite approximation error.
* **Precision.** The [independent check](independent.json) summed the absolute values of every rational coefficient of the calibrated 4,643 score. Its norm is about $6.54\times10^{37}$. With independent absolute input errors at most $2^{-b}$ and the selected functional fixed, the exact worst-case score error is that norm times $2^{-b}$. Guaranteeing a strictly positive score requires at least **135** fractional bits for the full replacement and **519** for the tiny one. Thus 80 bits leave both exposed to overlap, and 224 bits resolve only the full substitution. These are sensitivity thresholds for this score, not lower bounds on all possible decisions or promises about a particular rounding process. Real measurements with nonzero error cannot certify purity merely by returning zero.

## Cross-checks and transfer

The [source](source.py) enumerated the lattice directly and with completed-square bounds. It checked 128 short entries per packet by separate norm equations. CatOS independently reconstructed the odd principal counts through 127 for all six fields. In this range they are square indicators, so the check has limited discrimination. The reciprocal series on those six individual packets agreed with each direct hot sum within $2^{-200}$. These reciprocal values never reach the observer.

The [second implementation](independent.py) uses standard-library Decimal, Machin's formula for π, signed enumeration in completed-square coordinates and exact rational dot products. It reproduced all 16 target residuals, both middle input packets, the six exact cancellations, the positive scores and the obstruction. It does not import the original source, observer, Arb or solver code. This is a second implementation inside the same Lab. External replication is open.

**Transfer to a circle.** Insert a half-period translation in the heat trace of a circle. The resulting signed series has alternating signs. Poisson summation turns it into a sum over odd squares with the same leading curve. Both triples of adjacent integer scales had a two-source mixture matching the center's first observation. The shared tangent separated them by $6.15\times10^{-5}$ at 5,000 and $9.35\times10^{-6}$ at 8,000. A ratio also separates those particular mixtures. Each ratio has a different exact two-source impersonator, so retaining the two original values matters. Direct and reciprocal sums were independently enclosed. The [transfer](circle.json) tests the geometric law. It does not establish that the instrument invented the map between the two domains.

FormalGen verified [ten Lean statements](kernel.json), including the correction criterion and the concrete distinction at 137. An altered 136 bound was rejected by the statement lock. The analytic, matrix and numerical chain is not fully formalized. Sol reviewed the envelope, address selection and extrapolation from prefix rank. The investigator supplied the operator, tangent family and calibration method. The program nominated candidates and derived the exact residual corrections. It did not train weights or discover Poisson summation independently.

## Reproduction and next decision

Run `bash replay.sh` in this directory with the Lab Python 3.14, python-flint 0.9, NumPy, CatOS, FormalGen and Lean 4.37.1, plus system Python with Matplotlib. The replay accepts `MIRROR_PYTHON` or the existing disk-cached wheel. It uses one low-priority process per stage. The supplier writes only during recording. The reader imports no supplier or key. This is a code-level separation, not an adversarial sandbox.

The next experiment should change **who chooses the observation space**. On fresh fields, give the controller the residuals and coefficient actions, then ask it to find a pair of indistinguishable explanations requiring different corrections and request a coefficient that separates the pair. Require it to stop as soon as the residual is determined. Compare directly with fixed addresses, the uncorrected tolerance test and a rank-revealing linear solve. Keep the price of reading the long prefix visible.
