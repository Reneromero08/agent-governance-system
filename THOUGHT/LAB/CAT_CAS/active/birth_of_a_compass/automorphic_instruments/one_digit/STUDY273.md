# Study 273. What survives a prime transformation?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify273.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 derive a shared invariant before opening either Fourier chain
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two signed coefficients on the archived odd Picard series
OFF-FRAME: arithmetic synthesis, coherent readout and existing windows only

**A conserved area carries the missing signs. A second area tells us when to distrust a single-wave explanation.** The first lives between two columns of Fourier coefficients. The second compares the responses to two prime operators at different points in space. They use the same determinant in different spaces.

The [designer](derive273.py) started from arithmetic and spatial symmetries, with zero fitted rows. It chose $1+i$ and rediscovered the six-mode instrument. Independently, I derived a spatial instrument for an infinite wave and a way to reject its assumptions. We reused the 76 existing levels throughout.

![Area and the two-height test](INVARIANT273.png)

| Question | Evidence | Access charged |
|---|---|---|
| Can the Compass deduce the two signs without reading either target or the anchor? | [76/76 numerical fits](grade273.json) at ±0.012 per log | Six signed Fourier projections, four log norms |
| Do the two signs survive an infinite expansion? | [Eight existing windows](field273.json), IDs 4 through 11, under the operator argument below | 44 signed spatial evaluations, four log magnitudes |
| Can the observer notice a mixture? | [One chosen pair](sentinel273.json), equal sum of normalized waves 4 and 5, worst-case gap above 0.01013 | 80 signed spatial evaluations, four log magnitudes, exact inputs |

These are separate instruments. The 80-sample test reuses the 40 evaluations for the split primes at height 7 if already available. The archived three log readings of [272](STUDY272.md) alone still have their original limits. The assays here require coherent addition **before** taking magnitudes.

## 1. How much did the Compass have to be told?

[Plan](PLAN273.md), [code](derive273.py) and [output](design273.json) were frozen at **9a51f3fba** before grading. The investigator knew the [hand derivation](SIGNED_AREA.md) and chose a search language capable of expressing it. The designer runs without file reads, standard input, wave rows or sign labels after loading its library. The replay uses isolated Python without site packages and compares the output byte for byte.

The inputs are Gaussian integer arithmetic, the prime correspondences, rotation and reflection conventions, the scalar action on a simple odd Laplace eigenline, the disk of radius 23, the three requested locations, a path search, a polynomial grammar and a polarization primitive. The designer receives no selected prime, paths, local recurrence, invariant coefficients, recovery identities or table of modes. This is constrained symbolic deduction on a familiar question. Investigators had seen all the data. The Hecke correspondence came from the model, and the archive was already familiar.

### From the complex plane to a graph

Use the conventions of [De Clerck, Hartnoll and Yang, §§3 and 5.1 and Appendix B](https://arxiv.org/pdf/2507.08788#page=33). We work on the Gaussian Picard quotient and use the unit-invariant subspace. The real odd cusp wave changes sign under conjugation. Write $z=u+iv$ and let $h>0$ denote height. For Gaussian prime $q$ the normalized operator is

$$
T_q\psi(z,h)=\frac1{|q|}\left[\psi(qz,|q|h)+
\sum_{b\bmod q}\psi\left((z+b)/q,h/|q|\right)\right].
$$

The Fourier convention here uses $\exp(2\pi i\,\mathrm{Re}(\mu z))$. At an output frequency $\mu$, each branch $(az+b)/d$ has source frequency $k=\mu d/a$ when integral. The height factor contributes $1/N(d)$ per residue after normalization. All phases for this integral output are one and the $N(d)$ residues cancel that weight. The residue sum kills nonintegral frequencies. Rotate the sources by units and reflect to $a>b>0$ with the proper sign. Omit the zero axes and diagonals. This constructs the signed row, including any neighbors outside the disk. Write $c_\mu$ for the complex exponential coefficient with the common radial function removed. On this octant $c_{a+ib}=W_{ab}/4$ in the sine convention below.

The scalar action used here needs justification. On this unit-invariant space, associated indices have identical operators. Reflection exchanges $T_q$ with $T_{\bar q}$ by conjugating the residue representatives. A self-conjugate class or a sum of the two therefore preserves odd parity. The [Hecke operators](https://arxiv.org/pdf/2507.08788#page=33) preserve automorphy, commute with the Laplacian and are mutually commuting and self-adjoint in this convention. Cuspidality is preserved, as can also be seen from the missing constant mode at the single cusp. Thus on a **one-dimensional odd Laplace eigenspace**, each such preserving operator acts by a scalar. We make no simplicity assumption about the even space. An arbitrary superposition of odd states need not meet this hypothesis. A single split-prime operator need not preserve odd parity.

| Candidate up to units and conjugation | Result in the disk |
|---|---|
| $1+i$ | 97 paths, longest 7 vertices, both interior weights −1 |
| $2+i$ with its conjugate | Branch at $(3,2)$ |
| $3$ | 170 paths, longest 3 vertices, both weights +1 |
| $3+2i$ with its conjugate | Branch at $(2,1)$ |
| $4+i$ with its conjugate | Branch at $(2,1)$ |

A missing predecessor supplies a zero term at a root. Solving a uniform row for the next value determines the two-entry update. For $1+i$ it is $M_x(a,b)=(b,xb-a)$ with $x=-\lambda_{1+i}$. The two paths used by the selected instrument start as follows.

| Step | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| First | **2,1** | **3,1** | 4,2 | 6,2 | 8,4 | 12,4 |
| Second | **3,2** | 5,1 | 6,4 | 10,2 | 12,8 | 20,4 |

Bold entries were erased. On a real wave these paths extend indefinitely wherever multiplied by $1+i$, followed by conjugation to the octant. In fact $(a,b)\mapsto(a+b,a-b)$ and two steps double both coordinates. A root of odd norm has no predecessor. With $W_{21}=1$ this gives $x=W_{31}$.

### What was forced

On two columns $(a,b),(c,d)$ the code expands 14 monomials and 182 two-term expressions exactly, taking the operator eigenvalue as an indeterminate. The sole surviving expression up to overall sign is $ad-bc$. Prime 3 shares the law but lacks long enough paths to transport all three products in this disk. Doubling just the inward multiplicity leaves no invariant in this grammar.

The code slides this quantity on all relevant pairs. It seeks a masked product at one end and visible entries at the other. It finds 3, 2 and 6 formulas respectively for the anchor square and the two products. Of their 36 combinations the cheapest uses six distinct modes, maximum norm 160, sum 378. The cost comparison is confined to this library.

Set $(A,B,C,D,E,F)=(W_{42},W_{62},W_{84},W_{12,4},W_{51},W_{64})$. With any common nonzero scale $r$ multiplying these six entries, the generated results are

$$
H=B^2-AC=r^2,\quad X=BC-AD=r^2 W_{31},\quad Y=AF-BE=r^2 W_{32}.
$$

For example, take $(W_{21},W_{31})$ and $(0,W_{32})$. After two transfers their columns are $(A,B)$ and $(E,F)$. Their area $AF-BE$ still contains $W_{32}$. Aligning both chains at identical steps would give proportional columns and lose the area. **The relative shift is part of the measurement.**

## 2. Why expanding the grammar alone cannot find another independent law

This is my deduction beyond the designer. Suppose any function $F(a,b,c,d)$ is unchanged when the same $M_t$ acts on both columns for *every* scalar $t$ and every state. Combining the updates at $0$ and $t$ supplies both elementary row shears. If $\Delta=ad-bc\ne0$, those shears reduce the two-column matrix to $\operatorname{diag}(1,\Delta)$. Thus

$$
F(a,b,c,d)=F(1,0,0,\Delta).
$$

[Lean checks the reduction](CompassTransfer273.lean) over a field. It does not assume $F$ polynomial or continuous. This is a completeness result under a strong universal quantifier. It does not say that every physically realized configuration is reachable by moving along one actual ray. For polynomial $F$ over the reals the identity extends by continuity to zero area. In fact invariance on **all states at just two distinct parameters** suffices for a polynomial. The products $M_sM_t^{-1}$ and $M_t^{-1}M_s$ give nontrivial opposite shears. Their integer powers give infinitely many shear values. A polynomial constant at all those values is constant along the shear.

Three qualifications generate new predictions.

* If the transfer parameter is fixed, $a^2-xab+b^2$ is also conserved on one column.
* At zero area a nonzero column and its multiple keep their ratio. An arbitrary invariant need not forget this ratio. A detector based only on area can miss it.
* With many columns and one nonzero reference area $\Delta_{12}$, every other area obeys $\Delta_{12}\Delta_{ij}=\Delta_{1i}\Delta_{2j}-\Delta_{1j}\Delta_{2i}$. So $2n-3$ areas suffice to reconstruct all pairwise areas of $n$ columns in that chart. Reference choice matters for noise. The relation is algebraic and does not grant a cheaper physical sensor by itself.

## 3. What survives measurement

With signed projections available, each two-term cross product can be written as $u\cdot v$. Compare $\log\|u+v\|$ and $\log\|u-v\|$. The squared powers differ by $4u\cdot v$. A shared gain within each pair cancels. The two **values** $X/H,Y/H$ use the six coherent inputs. The four logged magnitudes are scored for **signs** only.

The [grader](grade273.py) uses exact integers for the stored decimals, computes every prediction before comparing with the erased labels, and checks all 304 input restorations. The largest deviations were below $4.18\cdot10^{-12}$ for $H$, $4.58\cdot10^{-12}$ for $X/H$, and $5.95\cdot10^{-12}$ for $Y/H$. The former collision on IDs 24 and 62 gives $+0.08321844$ and $-0.03970675$ for $X/H$. A cyclic reassignment preserving the six entries as a multiset gives 19/76 nominal pairs. Reversing just the second ray leaves every input magnitude unchanged and flips all 76 second answers. Giving one ray twenty times the positive gain preserves the nominal signs but reduces guaranteed pairs to 58 or 55 depending on which ray is larger.

**Exact input tolerance on this tick grid.** Each of the four coordinates in a comparison is distinct. For correct sign $s$, independent errors ±0.012 on the two output logs and nonzero norms, require

$$
2s\,u\cdot v>\tanh(0.024)(\|u\|^2+\|v\|^2).
$$

The difference is concave in each input separately, so its minimum on an independent additive error box occurs at a corner. Two separate two-coordinate minima cover the 16 corners. The grader encloses the threshold between adjacent $10^{-24}$ ticks using Arb, checks for a vanishing log input separately, and bisects the input radius on a $10^{-12}$ grid in units of $W_{21}=1$. Across these fits the safe radius is **0.005955172790**. At **0.005955172791**, lower $A,F$ and raise $E,B$ on ID 37 by that radius. The second sign loses its guarantee. The [independent witness](verify273.py) compares the actual powers on both sides. This is a threshold for this detector, archive and noise box. It does not assert a universal noise limit or realizability of every perturbation by another eigenwave.

## 4. From local prime operators to an infinite wave

The algebra below uses exactly one odd Laplace eigenline and a nonzero norm-five anchor. Simplicity here is about the Laplacian on the odd, unit-invariant subspace, with its full automorphic boundary condition. The laboratory has [existing enclosure arguments](STUDY271.md#independent-full-wave-checks) for IDs 4 through 11. The 76 numerical fits alone would not establish these hypotheses.

The first sign has a direct spatial measurement. The coefficient of $T_{1+i}\psi$ at $2+i$ has no divisor correction. Its upward direction $(1+i)(2+i)=1+3i$ is a reflected copy of $3+i$. Thus

$$
-T_{1+i}\psi=W_{31}\psi.
$$

The second sign requires a different construction. Set $\alpha=2+i$, $\beta=3+2i$, $D_\nu=T_\nu-T_{\bar\nu}$, $P=D_\alpha$, and $Q=D_\beta$. Each difference takes odd functions to even ones. Its product with another difference returns to the odd space. **Every such even response to this wave lies on one line.** Here is the argument for any $\nu$.

1. By commutation with the Laplacian and simplicity on the odd space, $P^2\psi=a\psi$ and $D_\nu P\psi=b_\nu\psi$.
2. At mode 1 the coefficient of $P\psi$ is $c_\alpha-c_{\bar\alpha}=2c_\alpha\ne0$ by the general Fourier action in [Appendix B, equation 144](https://arxiv.org/pdf/2507.08788#page=34). Therefore $a=\|P\psi\|^2/\|\psi\|^2>0$ by self-adjointness.
3. Commuting $D_\nu$ past $P$ once gives $aD_\nu\psi=b_\nu P\psi$. At mode 1 this fixes the ratio $b_\nu/a=c_\nu/c_\alpha$. Smoothness upgrades equality of the functions in the Hilbert space to equality everywhere, including zeros.

Consequently

$$
D_\nu\psi=\frac{c_\nu}{c_\alpha}P\psi,\qquad Q\psi=W_{32}P\psi.
$$

The identities have no division by a pointwise wave value. The readout must refuse a zero reference. No simplicity in the even sector or simultaneous Hecke eigenfunction assumption on the odd wave is needed.

### Why this reaches the primon coefficients

Let $g=P\psi/\sqrt a$. Reflection sends $\psi$ to $-\psi$ and preserves $g$. The symmetric half $S_\nu=(T_\nu+T_{\bar\nu})/2$ acts on $\psi$ by a scalar $s_\nu$ and by commutation acts on $g$ by the same scalar. $D_\nu$ exchanges $\psi$ and $g$ with multiplier $\sqrt a\,c_\nu/c_\alpha$. The two combinations $\psi\pm g$ therefore have Hecke eigenvalues

$$
t_\nu^\pm=s_\nu\pm\frac{\sqrt a}{2}\frac{c_\nu}{c_\alpha}.
$$

This is the operator version of the conjugate pair behind [equations 151–158 in Appendix C](https://arxiv.org/pdf/2507.08788#page=36). The inversion of the odd coefficients is established there. Our emphasis is on a common spatial reference and a way to try to falsify its use. One global exchange swaps the two branches for **all** primes simultaneously. Odd differences alone supply only their relative split. The symmetric responses and scale also matter. The two measured signs do not reconstruct every Euler factor, continue a finite product to its zeros or establish a physical claim about an actual singularity.

### Counting the spatial instrument

Take $z=1/7+i/11$. At height 3 use $(A,B)=(\psi,-T_{1+i}\psi)$. This costs one plus three evaluations. At height 7 use $(A,B)=(P\psi,Q\psi)$. Both conjugates are charged, $2(5+1)+2(13+1)=40$. In each pair read the difference of the two log magnitudes of $A+B$ and $A-B$ with a common gain. Its sign is the sign of $t=B/A$ because the squared difference is $4tA^2$. Singular readings are excluded by the following bounds.

[Direct substitution](field273.py) sums the entire radius-23 fit at the 44 spatial arguments in each of the eight windows. It includes the target terms in synthesizing the wave. The observer gets signed field samples, without Fourier labels. The fit and spatial wave are thus dependent. The finite ratios agree with the fitted targets to within $10^{-16}$. Omitting the last translate at $1+i$ reverses the first answer in IDs 4, 5, 7 and 9. This check uses numerical expansions. The following argument treats the infinite remainder.

### Nonzero references and the raw noise bill

Use $K_r^*(x)=e^{\pi r/2}K_{ir}(x)$, radial factor $hK_r^*(2\pi h|\mu|)$ and $W_{21}=1$. In the real basis the angular function is
$$
f_{ab}=\sin(2\pi a u)\sin(2\pi b v)-\sin(2\pi b u)\sin(2\pi a v).
$$
We reuse the [occupancy](wall271.json), [projection cap](field271.json) $|W_{ab}|\le R\sqrt{a^2+b^2}/2$ and [simplicity and target intervals](tight271.json) from 271. In particular $R\le71$ and $|r-r_0|\le10^{-7}$. These files are pinned. This study did not redo the PDE existence proofs.

The leading angular term of $\psi$ at norm 5 is $f_{21}$. For $P\psi$ each unit coefficient is $1/2$, giving $\cos(2\pi u)+\cos(2\pi v)$. For the remaining complex modes of $P\psi$ use $|c_\mu|\le R|\mu|/8$ on the original field, charging both upper sources and both possible divisor corrections. This costs at most $R(\sqrt5+1/\sqrt5)|\mu|/4$ per frequency. For the real odd expansion charge $R|\mu|$ per octant mode including its angular factor.

Here is the tail argument used in the [Arb replay](field273.py). In the [Bessel integral](https://dlmf.nist.gov/10.32.E9) shift the bilateral exponential to imaginary part $\pi/2-1$. The integrand is entire and the sides decay. With $v=x\sin(1)$, use $\cosh t\ge1+t^2/2$ to bound $|K_r^*(x)|$ by $e^{35-v}\sqrt{\pi/(2v)}$. Differentiation with respect to $r$ adds at most a factor $1+|t|$ in the integral, giving the bound $e^{35-v}(\sqrt{\pi/(2v)}+1/v)$. Evaluate the leading kernel at $r_0$ and pay the latter bound times $10^{-7}$. Sum all remaining directions below radius 4 explicitly. In the shell $j\le|\mu|<j+1$, use at most $(2j+3)^2$ points, length at most $j+1$, drop the square-root factor below one, and dominate the rest by the geometric series using the first ratio at $j=4$.

If $|A|\ge L>0$ and $l\le|t|\le u$, each signed field evaluation may be perturbed by at most $\eta$. The absolute weight sum $F$ is $1+3/\sqrt2$ or $12/\sqrt5+28/\sqrt{13}$. A sufficient condition at per-log error $p$ is

$$
 F\eta < L \min\{\min(1,l)-p\max(1,u),\ \max(1-u,l-1)\}.
$$

Indeed the stronger and weaker absolute inputs are $|A|(1+|t|)$ and $|A||1-|t||$. Subtract $F\eta$ from the stronger, add it to the weaker and require the log gap above $2p$. Using $\tanh p\le p$ gives the first term. The other keeps the weaker log defined. The [bounds](field273.json) cover **all eight** at $p=0.012$ and $\eta=2\cdot10^{-6}$ in these normalized field units. This raw tolerance differs from the one on the six projections. A lower gain before additive noise can remove the guarantee. Using the looser integer fee of 14 instead gives a sufficient common budget of $10^{-6}$ with the same log noise.

## 5. Can the Compass catch the wrong model?

**Exploratory follow-up.** Choose IDs 4 and 5 after seeing the two target intervals. Add height 8 at the same $z$. For a single eligible wave, the columns $P\psi,Q\psi$ evaluated at heights 7 and 8 are proportional. Their determinant is zero. For $u\psi_4+v\psi_5$, write $A_i(h)=(P\psi_i)(z,h)$ and $y_i=W_{32}^{(i)}$. The determinant is exactly

$$
uv(y_5-y_4)\,[A_4(7)A_5(8)-A_4(8)A_5(7)].
$$

[Interval arithmetic](mixture273.json) puts the factor multiplying $uv$ in $[6.0252,7.5548]\cdot10^{-9}$ in the stated units. Every genuine mixture of **this pair** has nonzero determinant with exact samples. A small admixture can be arbitrarily hard to detect. Equal target ratios or collinear spatial responses can also hide mixtures.

**Can four noisy logs see it?** Consider the equal sum in the chosen $W_{21}=1$ and $K^*$ normalization. Use exact signed inputs. Each height supplies a contrast

$$
C_h=\log|P\psi+Q\psi|-\log|P\psi-Q\psi|.
$$

For a single eligible wave with finite logs, $C_7=C_8$. Independent errors ±0.012 on all four logs allow measured drift $|\widehat C_7-\widehat C_8|\le0.048$. The mixture must have a true drift strictly above **0.096** to guarantee rejection by this test, since noise also applies to the mixture.

The initial enclosure gave a lower bound of 0.09384, too weak to conclude. The same ramified symmetry sharpens the largest omitted shell. $T_{1+i}$ commutes with $P$, so its eigenvalue on the even partner is also $-x$. At mode 1, the coefficient of the partner $P\psi$ is $1/2$, so each of its four norm-two coefficients is $-x/2$. The operator sup norm gives $|x|\le3/\sqrt2$. Replace just this shell's envelope by the resulting cap. The [check](sentinel273.py) evaluates the fractional linear ratio $(A_4y_4+A_5y_5)/(A_4+A_5)$ at all corners of each positive input box. It exceeds one throughout. The log contrast is monotone on that branch.

| Observed absolute drift | Lower bound | Upper bound |
|---|---:|---:|
| One eligible eigenwave | 0 | 0.048 |
| Equal sum of 4 and 5 | 0.058136890377 | 0.155314681102 |

This gives a refusal rule. Exceeding 0.048 rejects the single-line model under the declared sensor assumptions. A quiet result cannot certify purity. The noisy test costs 80 signed values and four logs. It has no pre-mixing error allowance in this calculation. The prediction uses the two earlier enclosures. We have no independent observation of this mixture.

## 6. What is verified and what to do next

[Thirteen Lean lemmas](CompassTransfer273.lean) check both shears, conservation and classification, the many-column identity, proportional and fixed-parameter cases, the abstract commuting step, elimination at one point, the mixture determinant and two integer budgets. The [prior algebra](CompassArea.lean) covers the particular identities. [FormalGen](../precision_limits273/) verifies the two linked integer budget laws with four transfers. The operator hypotheses, analytic estimates and enclosure procedures are outside the Lean kernel. [Four OpenCode Go DeepSeek Flash reviews](delegate273.json) challenged multiplicity, access and gauge assumptions. Two objections conflated odd Laplace simplicity with a stronger simultaneous eigenfunction requirement. The commuting argument resolves them.

Inside the working hypothesis that entropy is the boundary, the examples distinguish forgetting a common scale from erasing a relative orientation. The first can leave both signs accessible. The second can remove one exactly. The observation model decides which distinctions are available. This is an operational instance of the Canon hypothesis.

**Next inference.** For many split operators, a single eligible wave predicts rank at most one across spatial sites. A sum of $k$ such waves predicts rank at most $k$ by the outer-product expansion. Try to distinguish a bad sensor from a second eigencomponent by reserving a third site and predicting one entry from the other three in a two-by-two rectangle. Charge its conditioning and error before opening it. This tests a new implication on the same data without another band.

Use the Study 271 environment with managed disk Scratch, Python 3.14, NumPy 2.5.1, python-flint 0.9.0, Pillow 13.0.0, Lean 4.35.0 and the Lab FormalGen directory on the Python path. From this folder run

~~~sh
bash ../compass_cpu.sh -I -S -B derive273.py | cmp - design273.json
bash ../compass_cpu.sh verify273.py --check
bash ../compass_cpu.sh ../../../../../FORMALGEN/cli.py audit ../precision_limits273 --strict --verify-lean
bash ../compass_cpu.sh sentinel273.py --check
bash ../compass_cpu.sh plot273.py --check
~~~

The two-height log test and chart came after the paired receipts. Run the last two checks separately. See [Study 271](STUDY271.md#replay) for the original infinite-wave inputs.

Carrier: catalytic_tape
Geometry: simultaneous transfer and proportional spatial responses
Tape-native loop: borrow signed modes, record squared norms, undo every addition and compare bytes
Repro: bash ../compass_cpu.sh verify273.py --check
Hardware dependency: none
