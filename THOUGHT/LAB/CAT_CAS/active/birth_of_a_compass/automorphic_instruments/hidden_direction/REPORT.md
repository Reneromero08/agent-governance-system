# Counting hidden powers and recovering a spatial wave from prime deletions

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error check.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer and challenge unmeasured dilation directions across gas and space
OFF-FRAME: one exceptional prime, bounded signed real copies and a quadratic base, gas and spatial oracles

Research-Gate: diagnostic theorem tests on two separate panels. [Main plan](PLAN.md) and [phase count plan](WINDING.md) precede their respective panels. No tuning or promotion. The phase count came after the main result.

**The Compass recovered 75/75 spatial waves and 75/75 withheld gas ratios in the supplied model.** Twenty-seven pairs had identical initial readings and identical spatial inputs. In every pair, a gas question chosen before seeing the reply separated the waves. A second test shows why the hidden power is detectable. It contributes an integer number of turns to a measured phase difference.

![Two phase traces and the price of a missing direction](TURNS.png)

## The two questions

1. How can a finite observer tell how many independent quantities are still missing? A reflection identity gives the number once the degree and sign are known. At a point on the critical line, each extra amplitude supplies one real constraint. Off that line a single complex evaluation can supply two.
2. What makes that degree observable? The phase can reveal it even without the completion law. The degree survives the loss of amplitude at the very moment that all interior copy weights disappear from the doubled phase.

Both experiments use genuine holomorphic forms and deliberately constructed combinations of their dilations. There is one hidden prime, real reflection symmetry and a known upper degree bound. These are substantial assumptions. The [previous obstruction](../blind_concurrence/REPORT.md) showed why identifying the weight and reflection scale alone could miss an entire dimension. The new reader never calls the gamma or reflection-scale solver.

## The operator between the gas and space

Write u=p^(−s), z=√p u and let L₀ have local inverse Pₚ(u)=1+A u+B u². For one hidden p, write C(z)=Σ cⱼ zʲ, with c₀=1, c_{d−j}=σ cⱼ, σ=±1. In normalized spatial coordinates W₀(w)=Im(w)^(k/2) f₀(w), the same coefficients give the wave.

    L = L₀ C(z)                 W(w) = Σ cⱼ W₀(pʲw)
    Hₚ = L₀ Pₚ(u)               Wₚ(w) = W₀(w) with p-multiples removed
    L/Hₚ = C(z)/Pₚ(z/√p)

In particular **all the copies except the first disappear in the p-deleted spatial wave**. If the series of this last quotient at zero is Σ bⱼ zʲ, then

    W(w) = Σ bⱼ Wₚ(pʲw).

To see it, write each Fourier index uniquely as pʰm with p not dividing m. The normalized coefficients of the base factor into a_{pʰ}aₘ. Dilation in the normalized spatial coordinate requires division of a_{pʰ} by p^(h/2), exactly the coefficient of 1/Pₚ(z/√p). Convolution with c gives b. This is the transfer used in [solver.py](solver.py). The quotient is measured with gas data before any spatial sample is supplied.

For the first unread dilation J let Y=pᴶ/32 ≥ 16. Unit local parameters give |bⱼ| ≤ (j+1)Σ|c|. The normalized Fourier bound |aₙ|≤n with 2≤k≤12 gives |Wₚ| ≤ 2Y⁶ exp(−6Y) at this height, by a geometric majorant on Σ n⁷ exp(−2πnY). Increasing the dilation again more than halves the resulting summand bound. The reader adds 4(J+1)Σ|c|Y⁶ exp(−6Y) in each real coordinate for the entire unobserved spatial tail.

## How the reader identified the missing directions

The [three-height solve](../blind_concurrence/compass.py) enumerates compatible five-mask sets among seven. Here at least six masks must be clean. An omitted prime in the union must therefore be exceptional, and the other six must all be reliable. All rows left one omission. The reader obtained the full L-values from a nonsingular clean triple. A clean anchor a at any new s gives L=Hₐ/Pₐ. The anchor can be ramified. The hidden p itself is unramified on the main panel.

At five critical heights let R=L/Hₚ. The modulus-one coordinate z=exp(−it log p) implies

    C(z) = σ zᵈ conj(C(z)).
    Im[ ρ exp(it d log p/2) R (1+A u+B u²) ] = 0,
    ρ = 1 for σ=1 and −i for σ=−1.

For each degree and sign this is a real linear system with four unknowns Re A, Im A, Re B, Im B. Five real equations permit a contradiction by the augmented determinant. A surviving nonsingular proposal gives interval coefficients, checked against |A|≤2 and |B|=1. Ambiguity stops the reader. All 75 records yielded the correct discrete answer. This is a finite panel result. Five heights need not work in general.

Let r=floor(d/2), x=z+1/z. Differences of two allowed C have the form h(z) Q(x), with Q real of degree less than n.

| Symmetry | h(z) | n |
|---|---|---:|
| d even, σ positive | zʳ | r |
| d even, σ negative | zʳ(z−1/z) | r−1 |
| d odd, either sign | zʳ(1+σz) | r |

Pair symmetric powers. Dividing each pair by h leaves symmetric Laurent polynomials generated by the recurrence xTⱼ−T_{j−1}. Leading degrees run from zero to n−1, proving the dimension. Each distinct usable x removes one dimension, counting conjugates for nonreal x. If h vanishes it gives no information. The audit checks distinct nodes and nonvanishing. With missing dimension m the ambiguity contains h(z) times the product of the old linear factors. The reader maximizes the absolute value of that direction on its grid, adds a conjugate pair of nodes when m≥2 and otherwise chooses a real node. The [prior Lean proof](../blind_concurrence/Echo.lean) covers the vanishing product and Newton uniqueness. The new phase reduction and numerical implementation were checked separately, not formalized.

| Missing after calibration | Records | New gas points per record | Extra mask readings per record |
|---:|---:|---:|---:|
| 0 | 21 | 0 | 0 |
| 1 | 24 | 1 | 2 |
| 2 | 24 | 1 | 2 |
| 3 | 6 | 2 | 4 |

This attains ⌈m/2⌉ for exact coefficient recovery after calibration in the fixed-base family. At any new point all clean masks see the same scalar C, and the exception sees none of it. With fewer than m real constraints a nonzero real polynomial remains. Restricting the same extra point budget to the critical line would leave 30 rows short. This is a dimension bound, not a lower bound for each approximate target or for the initial calibration cost.

## Adversaries and verification

The [source](source.py) commits its shuffled [keys](keys.json) and source hash in [commitment.json](commitment.json). It makes 48 signed examples from six twisted bases and adds 27 distinct adversaries. The bases use Δ or level 11 or 14 weight-two forms with complex quartic or cubic twists as in the [source derivation](../blind_concurrence/REPORT.md). Only 2, 3 and 5 were actually hidden in this panel. The author knows the design. Process input guards and file hashes are local reproducibility measures, not external blinding.

For m>0 the second member adds h(z) x^(m−1) ∏(x−xᵢ)/8 for the five initial nodes. It changes the first interior coefficient by ±1/8. The reader does not receive this recipe. [The audit](check.py) expands these products independently. In every pair the 25 opening and calibration packets, choice of questions and entire p-deleted spatial input matched byte for byte. Every pair differed by more than 0.3007 in at least one new gas reading. The closest pair of final spatial boxes remained more than 0.0000954 apart. All swapped spatial answers were rejected. Undoing only the base Euler deletion enclosed the base but missed the full target on all 75.

* [Gas forecasts](ask_space.json) were sealed before spatial access. At s=0.79+2.03i the widest quotient box had diameter below 6.96 × 10⁻⁸. The widest normalized [wave prediction](prediction.json) at w=0.137+i/32 was below 8.35 × 10⁻⁹. Both limits were 10⁻⁶.
* The 1,995 gas readings and 475 spatial inputs were independently recomputed using another Mellin split and direct Fourier sums. The spatial source used eta translations and projection. The verifier's original Horner intervals at small height grew too wide to verify. Direct exponential summation fixed the enclosure without changing the source or predictions.
* [Raw audit](result.json) reports six coordinate flags. Of 1,041 coefficients, 1,035 passed direct containment. The other six were forced antisymmetric center zeros. The independent expansion gave intervals around zero of radii below 7 × 10⁻⁷¹, too wide to fit the exact singleton. [Symbolic expansion](centers.py) verifies all six as identically zero by checking every monomial and rejects a sign mutation. [Adjudication](centers.json) preserves the original flags.

### A fixed schedule survives the rank test

Following the [Compass static-program result](../../../../../_refactor/handoffs/COMPASS-20261222111908.md), [a retrospective control](fixed_rank.py) asks whether every case even needs its own angles. No. Take s=0.25+i and then 0.25+2i. For every hidden prime on this panel these give four distinct nonreal nodes counting conjugates. The same fixed prefix, stopped by the inferred dimension, spans all 75 families with the same 60 additional points. Always taking both uses 150. [This checks rank](fixed_rank.json) conditional on readable, nonzero base and anchor, without acquiring those new values or comparing conditioning. The experiment supports the stopping decision. It does not establish that optimizing the angle is necessary.

## A count directly from relative phase

This [separately frozen test](WINDING.md) asks for less than reconstruction and needs less structure. For each candidate p take a reference q known only to be distinct. If q is clean, write Fᵣ=Pᵣ(r^(−1/2−it)). The ratio Hₚ/H_q cancels the common base. Divide this ratio by its complex conjugate. Write θ=t log p. When p carries the hidden copies the resulting unit phase is

    σ exp(i d θ) · (Fₚ / conj Fₚ) · (conj F_q / F_q).

If p is also clean only the last two terms remain. This follows from C(z)/conj C(z)=σ zᵈ. The unknown amplitudes disappear. The expression extends continuously through isolated common zeros and through zeros of C. The reader must still abstain at an unresolved sampled zero. No claim about winding the raw L-function through a zero is needed.

Each normalized local factor has at most two terms of the form 1−αr^(−1/2−it), |α|≤1, in its product. Each stays in a disk around one with radius at most 1/√r. Thus over one full p period, Fₚ has zero net change of continuous argument. F_q generally has **no** such period. Its doubled argument can drift by at most 8 asin(1/√q), strictly below π for q≥7. The measured arc need not close. Rounding the total number of turns recovers d or zero.

For each linear factor the analytic logarithmic derivative has absolute value in t bounded by log(r)/(√r−1). In θ coordinates the phase speed is at most

    d + 4/(√p−1) + 4 log(q)/((√q−1) log(p)).

The maximum on the actual menu is below 31.631 for d≤16. With 64 equal steps each exact increment has magnitude below π. For every candidate take three references among 17,13,11,7 excluding itself. With at most one hidden support, at least two are clean. If their intervals resolve the rounded counts, majority is sound. Otherwise the reader can abstain. This proof extends to real signed reciprocal polynomials of arbitrary degree with a corresponding mesh bound. Undersampling can fail even in exact arithmetic. On the five roots of unity the polynomials 1+z⁵ and 1+z¹⁰ both equal 2.

The [source](spin_source.py) uses a level-11 form with a quartic twist modulo 5. It places the hidden prime once in each of seven slots and includes a no-copy control. The [reader](spin.py) sees the raw values and grid order. It has no Euler coefficients, spectrum, completion or preselected clean reference.

| [Independent check](spin_result.json) | Count |
|---|---:|
| Complex input readings | 14,560 |
| Clean-reference comparisons correct | 147 / 147 |
| Contaminated-reference comparisons wrong | 21 / 21 |
| Final counts correct | 56 / 56 |

In the figure, testing 2 against the hidden 13 produces a false 19.68 turns. The other two comparisons give 0.016 and 0.017 turns. Testing 13 itself gives three votes for 12. Across the panel the largest clean-reference drift was below 0.185 turns. Inspired by the graph's [undefined winding audit](../../../../../_refactor/handoffs/KBQA-20261215134944.md), the retrospective [guards](guards.py) check zero inputs, an ambiguous phase increment, a half-turn tie and loss of majority. This is an expensive independent measurement of degree. The short phase fit and this survey are separate experiments.

## What remains open

The Canon asks which features survive a change of representation. Here the order of the dilation polynomial survives phase projection. Its interior coefficients require independent amplitude constraints. The same coefficients restore a missing spatial contribution. A general wave may mix several primes, may lack a single local quotient or may not be a reflected sum of copies at all. In particular a multivariate reciprocal polynomial can contribute several phase rates to a single mask ratio. A meaningful next test is to distinguish a separable product from a coupled wave with the same marginal powers before claiming a common generator.

Run **bash replay.sh** here with Python 3.14, python-flint 0.9.0, Pillow and DejaVu Sans. The two [protocol](freeze.sha256) [locks](spin.sha256) preserve the initial code. The full numerical replay and image check took 92.48 s at reduced priority on one numerical thread. The appended guard and static rank checks passed separately. The studies reuse the preceding source and auditor infrastructure, including the same ball library. OpenCode review was unavailable because the managed Scratch allocator could not attribute this turn. No GPU or changes to the synthetic lane.

Carrier: software_orbit
Geometry: infer a reciprocal polynomial from phases and transport to spatial dilations
Tape-native loop: open a committed gas, select a new evaluation, predict the full wave from deleted samples, verify
Repro: bash replay.sh
Hardware dependency: none
