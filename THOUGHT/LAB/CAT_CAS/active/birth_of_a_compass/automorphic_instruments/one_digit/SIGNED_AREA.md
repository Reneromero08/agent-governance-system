# A conserved area behind the two signs

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh signed_area.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 ask how one arithmetic symmetry carries two erased signs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: analytic follow-up to the same 76 odd Picard fits
OFF-FRAME: hypothetical access to coherent projections, no new band

The sign of a small Fourier coefficient can survive in the relative orientation of other coefficients. This is an analytic follow-up to [Study 272](STUDY272.md). We checked a formula, with no parameter fitting, new bands or measurement search. The open question is whether the sensor can access the required projections.

## A two-dimensional law

Let $W_{ab}$ denote the real sine coefficients normalized by the coefficient at $(2,1)$. The hidden answers are $x=W_{31}$ and $y=W_{32}$. Define

$$
T(a,b)=(a+b,a-b),\qquad T^2(a,b)=(2a,2b).
$$

This takes the conjugate of a Gaussian integer and multiplies by $1+i$. It doubles the norm. Follow the two chains from $(2,1)$ and $(3,2)$. Allow a common nonzero real scale $r$.

| Step | First chain | Second chain |
|---|---|---|
| 0 | $(2,1)$, scale $r$ | $(3,2)$, hidden $ry$ |
| 1 | $(3,1)$, hidden $rx$ | $(5,1)$, $E$ |
| 2 | $(4,2)$, $A$ | $(6,4)$, $F$ |
| 3 | $(6,2)$, $B$ | |
| 4 | $(8,4)$, $C$ | |
| 5 | $(12,4)$, $D$ | |

**Hypothesis.** Both chains belong to the same ramified Hecke recurrence. This is the structure already used for compression in [Study 258](SAMPLING258.md#the-closer-line-need-not-be-a-separate-unknown). One sufficient setting is a single conjugate pair of Hecke eigenforms in the trivial unit convention, with their odd difference and a nonzero anchor. The odd wave need not be a simultaneous eigenform of the split operators. See [De Clerck, Hartnoll and Yang, equations 83–87](https://arxiv.org/pdf/2507.08788#page=19).

Indeed for an odd norm, the underlying Gaussian direction is coprime to $1+i$. Multiplying by its powers contributes the same local factor in both conjugate branches since the conjugate prime is an associate. Returning to the chosen octant with $T$ conjugates the direction, giving a minus sign on the odd difference at each step. Thus $x=-c_{1+i}$ in this convention. The sign-adjusted prime-power recurrence is

$$
P_0=1,\quad P_1=x,\quad P_{n+1}=xP_n-P_{n-1}.
$$

The two chains have values $rP_n$ and $ryP_n$. These are [Chebyshev polynomials of the second kind](https://dlmf.nist.gov/18.5.E2) evaluated at $x/2$. The transfer matrix

$$
M_x=\begin{pmatrix}x&-1\\1&0\end{pmatrix}
$$

has determinant one and trace $x$. Consequently adjacent states on the first chain preserve a signed area, $P_n^2-P_{n-1}P_{n+1}=1$. Skipping an index introduces the trace. In particular,

$$
H=B^2-AC=r^2,\qquad X=BC-AD=r^2x,\qquad Y=AF-BE=r^2y.
$$

For the last equality use $E=rxy$, $F=yA$ and $A^2-rxB=r^2$. These identities recover both signs without division. $X/H$ and $Y/H$ also recover the values. The gain cancels. No division by a potentially tiny target is involved. A common scale is essential to the value formulas.

The recurrence is established mathematics. The particular choice of six off-target coordinates and the following readout are deductions for this experiment. [Six Lean lemmas](CompassArea.lean) verify the algebra assuming the recurrence, including area preservation and the two recovery identities. They do not establish the recurrence on an arbitrary wave.

## Changing what the detector sees

Take $u=(B,-A)$, $v=(C,D)$ and $w=(-E,-F)$. Then $X=u\cdot v$ and $Y=u\cdot w$. For each $z=v,w$ the sensor can in principle compare two magnitudes,

$$
\|u+z\|^2-\|u-z\|^2=4u\cdot z.
$$

An unknown gain cancels if it is common to the two readings in a comparison. In log-norm units the absolute margin is $\operatorname{atanh} q$, where $q=|\|u+z\|^2-\|u-z\|^2|/(\|u+z\|^2+\|u-z\|^2)$. The sufficient condition $q>2p$ at per-log error $p$ follows from $\operatorname{atanh}q\ge q$.

**The mixing must precede taking magnitudes.** Changing $w$ to $-w$ leaves the individual component magnitudes unchanged and reverses the answer. This is a new sensor assumption. It does not reconstruct the signs from the three old logs or defeat the [24/62 obstruction](../../../../../_refactor/handoffs/PRIMONSWARM-20261216012916.md) on that instrument.

## Substitution on the 76 stored fits

[Exact rational replay](signed_area.py) extracts six signed entries from each radius-23 fit. It withholds both target entries and the anchor from the readout and then scores all predictions. There was no split by population. All entries come from joint numerical fits, and the fits had already been used to study other questions.

| Check | Result |
|---|---:|
| Correct sign pairs | 76/76 |
| Largest absolute deviation of $H$ from 1 | < $4.18\times10^{-12}$ |
| Largest absolute error of $X/H$ | < $4.58\times10^{-12}$ |
| Largest absolute error of $Y/H$ | < $5.95\times10^{-12}$ |
| Smallest norm-10 contrast $q$ | 0.0395516 on ID 62 |
| Smallest norm-13 contrast $q$ | 0.0296016 on ID 37 |

In particular $X/H$ is +0.08321843946 on 24 and −0.03970674816 on 62. The minimum $q$ exceeds $0.024$. With exact input projections **all 76 pairs would survive** bounded errors of ±0.012 applied to each of the four output log norms. The price of the signed inputs, coherent mixing and sensitivity to errors before mixing remain open. Numerical agreement can arise from the same underlying mathematical structure in the solver and readout. This checks the consistency of the fits. It gives no independent evidence of black-hole dynamics.

Reproduce from this folder in the existing Lab environment with disk Scratch.

~~~sh
bash ../compass_cpu.sh signed_area.py
nice -n 14 taskset -c 8 lean -j1 CompassArea.lean
~~~

**Decisive next test.** Give a receiver only signed spatial samples with a declared calibration budget. Compute the four projections directly using weighted spatial integrals with the sine basis of [Study 270](STUDY270.md#geometry-and-reflection). Price the radial Bessel normalization, any spectral information used, truncation, quadrature, relative gain and errors before mixing. Compare with two direct projections onto the targets at identical cost. A cheaper or better-conditioned direct readout would leave the algebra intact while defeating a claim of instrument advantage. Use an independent reconstruction for grading.

Carrier: catalytic_tape
Geometry: conserved area of two successive coefficient vectors
Tape-native loop: borrow two rational words, add or subtract the second vector, read squared length, invert and verify restoration
Repro: bash ../compass_cpu.sh signed_area.py
Hardware dependency: none for the algebra. Physical coherent access remains open.
