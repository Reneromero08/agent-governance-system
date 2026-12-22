# How the same wave can be predictable and unidentified

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error check.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer complex Euler factors before testing scalar reflection
OFF-FRAME: known primes, at most two exceptional masks, supplied degree cap and gamma family

Research-Gate: diagnostic theorem transfer. Frozen [plan](PLAN.md), one panel, no optimization. Counterexample and informed fixed comparison developed after scoring.

## The result

The Compass received 72 anonymous sets of prime-deleted readings. It recovered the reflection law in its supplied family and correctly predicted all 72 withheld complex values across the critical line. It recovered 396 local polynomials, including 110 of degree below two. It had no list of reliable primes.

**A successful reflection test does not identify the wave.** Two distinct holomorphic cusp waves give the very same answers on all seven prime masks at all five points. They have the same reflection law. We can say precisely why one additional point suffices within their six-parameter family.

![Five points and one free parameter](PAIR.png)

## A different geometry in the complex plane

The [previous line intersection](../target_first/REPORT.md) needed a real trace and determinant one at two known good primes. Complex twists remove those assumptions. Instead use three heights sⱼ=1/2+itⱼ with tⱼ equal to 0.4, 1.4 and 2.6. At a reliable prime p, deleting multiples of p produces the following relation with the full value L.

    uⱼ = p^(−sⱼ)       Zⱼ = 1/L(sⱼ)
    Hₚ(sⱼ) Zⱼ = 1 + Aₚ uⱼ + Bₚ uⱼ²

Both local coefficients can be complex. Interpolate the right polynomial at zero using weights wⱼ=uₗuₘ/((uⱼ−uₗ)(uⱼ−uₘ)), where l,m are the other two indices. Each mask gives **one plane in three complex coordinates**.

    Σⱼ wⱼ Hₚ(sⱼ) Zⱼ = 1

Three independent rows fix all three reciprocals. Substitution recovers A and B. This generalizes to degree d at d+1 heights with distinct nodes for each mask. It fails at zeros or deficient rank. The supplied degree bound and constant term are essential. With one fewer height and otherwise unrestricted degree-d coefficients, any proposed nonzero full values admit local interpolants through the data and the constant at zero.

At most two of seven primes can violate this law in the model. Any two sets of five intersect in at least three. If every possible common triple has full rank, the exact reciprocals are unique, even with undisclosed exceptions. [The reader](compass.py) checks all 21 five-sets directly with complex balls. It solves a nonsingular triple, checks every remaining linear constraint and keeps the union of surviving boxes. Valid sets cannot be lost by these necessary tests. A set without a certified triple stops the reader. Input disks of radius 10⁻¹⁸ are covered by squares. On this panel all and only truly clean five-sets survived. This last equality was graded, never assumed.

The same equations also say where to look next. The candidate sets form a family of possible trusted instruments. At sₐ=0.37+1.91i query the smallest set of primes intersecting every member. Each member then provides at least one putatively valid reading to divide by its local factor. Retain a union across the surviving members.

## What was discovered and what was supplied

The [emitter](emit.py) uses the discriminant Δ and the weight-two newforms of levels 11, 14 and 15 in [Martin and Ono, Theorem 1](https://uva.theopenscholar.com/files/ken-ono/files/026_8.pdf#page=2). Each is taken untwisted, with the two cubic characters mod 13 and, where coprime, both quartic characters mod 5. Each of these 18 bases contributes four dilation polynomials in the [plan](PLAN.md). The 72 rows include 56 complex twists. They share bases. These are constructed automorphic examples, not 72 independent spectral discoveries.

The reader gets the primes and heights, the degree and error bounds, and the template

    Gₖ(s) = (2π)^(−s) Γ(s+(k−1)/2)
    Λ(s) = D^(s/2) Gₖ(s) L(s) = ε conj(Λ(1−conj(s))).

It receives no eta products, eigenlines, twists, dilation supports or true parameters. The template includes the conjugation rule and |ε|=1. At each candidate even weight 2 through 34, the ratio of GₖL to its conjugate on the critical line must be εD^(−it). The first two heights differ by one, giving log D modulo 2π. Enumerate wraps compatible with integer 1 ≤ D ≤ 100000. Require one common ε at all three heights. An ambiguous result blocks the prediction. The inferred D is a reflection scale, which can exceed the primitive conductor because of copies.

The hidden point sᵦ=0.63+1.91i equals 1−conj(sₐ). Predict

    L(sᵦ) = ε D^((conj(sₐ)−sᵦ)/2) conj(Gₖ(sₐ) L(sₐ)) / Gₖ(sᵦ).

This forecasts a reflected point after measuring its partner. It does not extrapolate a completely new height. Reconstructing the law inside the supplied template leaves discovery of the template open.

## Score, cost and falsifiers

| Test | Result |
|---|---|
| Weight, scale and root number | 72/72 correct or enclosed |
| Three full critical values | 216/216 enclosed |
| Local polynomial coefficients | Both enclosed on 396/396 reliable masks |
| Degrees 0, 1, 2 | 50, 60, 286 masks |
| Anchor and withheld reflected value | 72/72 for each |
| Largest reflected diameter | 2.97 × 10⁻¹² or less, limit 10⁻⁷ |
| Last training height from a different base form | 4/4 rejected |
| Last training height from opposite middle coefficient | 36/36 passed the same law |
| Switch only at withheld point to opposite middle coefficient | 36/36 outside the prediction by more than 0.1609 |

The last two controls separate detecting origin from testing a consequence of common origin. The middle coefficient changes while the phase and reliable local factors remain the same. The two height-by-height descriptions can both pass. At a reflected pair the magnitudes must also match the transport rule. A change between partners fails.

| Design | Opening | Extra readings | Correct | Abstained |
|---|---:|---:|---:|---:|
| Unknown exceptions, seven masks | 1,512 | 108 | 72 | 0 |
| Fixed 2,3,5 | 648 | 18 | 18 | 54 |
| Fixed 11,13,17 with knowledge of the support | 648 | 72 | 72 | 0 |

The actual requests were {5} on 36 rows, {2} on 18, and {2,3,5} on 18. The fixed comparator fits the same equations by a direct nine-variable solve. The last row is retrospective. The design reveals that exceptions can occur only at 2,3,5,7. The other three masks suffice even with lower degrees. **That information saves 900 readings on this panel.** No general cost advantage is demonstrated. Counts are per design and exclude emission and audit. [Requests](requests.json), [answers](answers.json), [audit](audit.json), [fixed controls](fixed.json).

## Exact ambiguity even when the hidden test passes

The following argument was developed after scoring. Fix the weight-two level-11 form f. Write z=2^(1/2−s) and x=z+1/z. Multiply L_f by a polynomial C(z) with real symmetric coefficients, degree 12 and endpoints 1. In the spatial wave these are normalized copies of f at dilations 2ʲ. They are cusp forms at level 11·2¹²=45056 in the old space, not distinct primitive eigenforms. Symmetry gives C(z)=z¹²C(1/z), so every member has the same completed reflection and root number. Every odd prime mask multiplies the same C by its own depleted base. The 2 mask sees only the constant term.

The difference of any two such polynomials has the form z⁶P(x) with deg P ≤ 5. Indeed, dividing by z⁶ pairs powers zʲ+z^(−j), generated by the recurrence T₀=2, T₁=x, T_{j+1}=x Tⱼ−T_{j−1}. These span degrees zero through five. Each observed x imposes one evaluation where the depleted base does not vanish. Our three critical points give three real x values. The off-line points give a nonreal conjugate pair. This is five distinct nodes and five real constraints.

    C₀ = 1 + z¹²
    C₁ = C₀ + z⁶ ∏ⱼ (x − xⱼ)

The product has real coefficients. Its lowest and highest z powers after multiplication by z⁶ are 1 and 11. It preserves both endpoints. These are exactly equal readings on **all 35** mask-point combinations, including those never requested. A deterministic policy restricted to these nodes follows the identical path on both waves. It also holds conditional on any fixed random seed. More prime masks at the same points cannot help. The common readings are an identity, independent of working precision.

[Interval verification](obstruction.py) checks the five nodes, real symmetry, nonvanishing observation factors on mask 3, and the reader's shared answers. At the new real point s=5.5, mask 3 separates the pair by [0.02714588 or more](obstruction.json). The gap uses a direct Dirichlet sum with the multiples of 3 skipped. This sixth x is distinct. Hence within this fixed-base family it also determines the last free coordinate. The intervention was selected by analysis, not learned by the observer.

More generally, for scale Np^(2r) under the same normalization, differences have degree at most r−1 in x after removing zʳ. Count distinct usable x nodes **closed under conjugation**. Fewer than r leave a nonzero real vanishing polynomial. At r the difference must vanish identically. The count assumes exact values and a known nonvanishing base response at each node. It gives no conditioning bound. [Lean](Echo.lean) checks the exact root criterion, Newton interpolation uniqueness and equality of adaptive transcripts under a factored difference, using [FormalGen](kernel.json) with a rejected statement mutation. The translation to automorphic forms, the analytic tail bounds and the numerical code are outside that proof.

## Construction, leakage and replay

* The emitter expands the eta products using the pentagonal series. In the normalization f(z)=Σ aₙ n^((k−1)/2) exp(2πinz), a primitive twist by χ multiplies aₙ by χ(n). The inversion of each untwisted product pairs d with N/d in the eta factors, giving sign +1. For (q,N)=1 the twisted scale is Nq² with root χ(N)τ(χ)²/q. To see the sign, apply Fricke inversion to the translated base at a/q, using b with abN≡−1 mod q. The matrix with rows ((1+abN)/q,a),(Nb,q) is in Γ₀(N) and takes −1/(N(z+b/q)) to a/q−1/(Nq²z). Reindex the translated terms by b. The factor is χ(−N)τ(χ)/τ(conj χ). See the [translate derivation](../blind_cusps/CUSPS.md). Modulus one uses the untwisted identity.
* Emit masked values by multiplying the twisted full Mellin value by the local inverse polynomial using aₚ and aₚ²−a_{p²}, with a here denoting twisted coefficients. Remove any copy whose dilation is divisible by p. This construction explicitly supplies local structure to the **source**. The program receives only rounded complex data. Local degree two and the completion family were hypothesized in advance.
* The [audit](check.py) builds eta coefficients again from the logarithmic derivative. It splits the Mellin integral at 6/5 times the self-dual height instead of the self-dual point. It checks 1,620 wire readings, all recovered polynomials and values, using the same mathematical reflection identity and ball library. On Re s=5.5 at Im s=0.7 it separately deletes multiples from the base series through 3,000 terms, applies clean copies and compares with the inferred local responses. All 396 residuals contained zero and had upper magnitudes under 5.68·10⁻¹³. For the normalized bound |aₙ|≤n, the omitted right-hand tail is at most 3000^(−3.5)/3.5. Mellin tails use the [previous exponential bound](../target_first/REPORT.md). These are numerical checks conditional on the analytic formulas.
* [Hashes](freeze.sha256) cover design, emitter, reader, driver and wire helper. The first [run](run.sh) wrote the shuffled records and sealed the predictions before checking keys. The grader fixes the answer digest. The solver file guard excludes keys. Author knowledge, shared libraries and local files preclude a claim of external blinding. OpenCode delegate review was unavailable because the managed Scratch allocator could not identify this turn.
* Run **bash replay.sh** here with Python 3.14, python-flint 0.9.0, Pillow, DejaVu Sans and the Lab FormalGen/Lean installation. The frozen driver's original check compared Python tuples against JSON lists and reported false drift. [Replay](compare.py) runs the unchanged solver with the same guard and compares serialized bytes instead. Requests and answers matched exactly. Full replay took 24.36 s at reduced priority, one numerical thread, about 738 MiB peak RSS and no GPU.

## Where this points

In the Canon's question about reconstructing the same invariant with different parts of the boundary hidden, there are now two distinct resources. Changing primes exposes the local arithmetic. Changing the evaluation point constrains how copies of one source are combined. At fixed points even infinitely many prime masks cannot see this example's missing coordinate. The next global test should require a commitment to a single wave **before** the challenge point is chosen. A fresh point outside the known zeros of a difference tests that commitment. The remaining challenge is to discover support and bound freedom without receiving the copy family or the completion template.

Carrier: software_orbit
Geometry: solve common reciprocal values across primes and test reflected transport
Tape-native loop: read anonymous packets, infer admissible polynomials, predict a hidden height, check independently
Repro: bash replay.sh
Hardware dependency: none
