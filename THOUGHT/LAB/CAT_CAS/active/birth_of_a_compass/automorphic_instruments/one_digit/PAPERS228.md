# Which of Neon’s papers changes the next Compass measurement?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh tail228.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

Two of the ten preprints led to calculations in this run. The
remaining papers suggest tests or computational techniques. Their
results have different assumptions.

### The counting problem

[Alkan, equations (1.1)–(1.2), Proposition 3.1](https://arxiv.org/pdf/2612.01091)
does cite Hartnoll and Yang. For a primorial $N_m$, summing
$\varphi(N_m)/\ell$ over integers with radical $N_m$ gives
**exactly** one. Dividing $\ell$ by $N_m$ leaves the allowed prime
support, with arbitrary nonnegative exponents. Cutting the sum in
energy gives an approximation. The paper fixes a finite set $P$,
counts its states $\Psi_P(y)$ below norm $y$, and at inverse
temperature one bounds the omitted mass above $n$ by
$\int_n^\infty\Psi_P(y)y^{-2}dy$. It separately studies the
free-energy cost of omitting prime ideals beyond a norm cutoff.

The [radical experiments](../../divisor_tesseract/README.md) ask
what support forgets about an individual state. Summing all the
allowed multiplicities is a different operation. The Compass sees
a logarithm of a weighted product at complex arguments. Its
frequencies have prime-power support and a $1/k$ weight. That led
to the [binomial count](BOUND228.md), which includes both signs
of the frequency response. Alkan's bound cannot by itself certify
a Maass coefficient or repair historical misfits on another grid.

### Two kinds of near-singularity inverse problem

[Hartnoll and Yang](https://arxiv.org/abs/2502.02661) supply the
odd modular setting for [these five reconstructions](WAVES228.md).
[De Clerck, Hartnoll and Yang, §5](https://arxiv.org/pdf/2507.08788#page=22)
give the Gaussian and Eisenstein extensions. Split primes of the
same norm carry different angular factors. The [three-reading
experiment](SPLIT228.md) uses that fact on two isolated factors
and exhibits an ambiguity once a third factor is included.
Quantifying what the unresolved rest of the product can imitate
is essential before attempting transfer to a whole Bianchi form.

[Hartnoll and Zhiboedov](https://arxiv.org/abs/2609.07514)
use the large-overtone dependence of
$\partial\omega_n/\partial k^2$ at zero boundary momentum to
isolate Kasner exponents from bulk-dependent contributions.
[Xiao, Nian and Li](https://arxiv.org/abs/2609.17426) study
separate spectral channels for temporal and spatial scaling.
A useful next test would hold back some overtones and vary the
bulk geometry while preserving a chosen exponent. The observable
there is a quasinormal frequency. It has no identified equivalence
to the Maass weights or the prime-power harmonics measured here.

### Memory and data are separate costs

[Morrison Orozco, Sheffield and Williams](https://arxiv.org/pdf/2610.24377)
give near-linear time for the discrete Fourier transform with
logarithmic free space and polynomial catalytic space. Their
output convention permits a designated dirty region to receive
the XOR of the answer. Other workspace must be restored.
[Arvind, Chakraborty and Datta](https://arxiv.org/abs/2512.09374)
study isolation and decision-to-search reductions with catalytic
workspace. The actual projections here evaluate at $\log q$,
usually off the ordinary DFT bins. Any implementation based on
a catalytic FFT would need an interpolation, precision and
restoration audit. Its resource claim would concern computation.
The reduction from 31,678 to 1,978 readings follows from the
observer design and uses no catalytic speedup.

### Priors and reference forms

[Tomczak](https://arxiv.org/abs/2606.08353) studies families
with prime-power conductors. [Bieri and collaborators](https://arxiv.org/abs/2603.17681)
analyze saliency for elliptic-curve rank predictions. A prior
trained on analogous data would need to improve held-out cases
at fixed observation cost and survive permutations of the family
labels. Neither study supplies a prior for our five level-one
forms. The present local bound $q^{7/64}+q^{-7/64}$ uses no
distribution on weights.

[Tanaka](https://arxiv.org/abs/2601.21588) constructs forms using
real-quadratic Hecke characters. Finite-order examples could
supply algebraic checks once the level, character, ramified
factors and reflection law are specified. One cannot simply
insert them into a level-one computation. [Lu, Zaman and
Zhao](https://arxiv.org/pdf/2602.03626) use FLINT for quadratic
Dirichlet functions. Our conditional enclosures use python-flint
0.9.0. There is no transfer of certification from their computation
to the [spectral existence assumption](WAVES228.md).

carrier: catalytic_tape
geometry: energy cutoffs, angular resolution and the cost of reading an observable
tape-native loop: identify support, derive the relevant bound, check the instrument and exhibit a failure
repro: bash ../compass_cpu.sh tail228.py --check
hardware dependency: none
