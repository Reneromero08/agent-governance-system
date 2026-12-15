# Study 269. Can different prime weights save the same readings?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify269.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test for any globally compatible Picard wave in a log-magnitude packet
BRANCH_STATUS: OPEN
OFF_MOONSHOT: odd spatial inversion on the 76 archived levels with movable low weights
OFF-FRAME: tests compatibility without identifying a physical state

**No admissible wave survives at any of the 76 tested levels under the bounds below.** Releasing the low prime weights does not repair these two synthetic witnesses. Two readings of each packet already conflict with the spatial inversion law of an odd Picard wave. This is a conditional rejection of those data. An empty family supplies no midpoint.

[Study 268](STUDY268.md) fixed the low coefficients and covered every real spectral parameter from 28 to 51. This study frees the low coefficients and checks **76 closed intervals**, each extending $10^{-7}$ either side of an archived seed. It does not cover the gaps between them. The test uses the full wave's spatial symmetry, a stronger requirement than odd reflection in one angular channel. No new levels or bands.

![The observed log difference falls between the allowed intervals.](PAIR269.png)

## What crossed the boundary?

Enter **entropy is the boundary** as the [working rule](../../../../DIRECTION_LOCK.md#why). The instrument retains real log magnitudes. It loses phase and a common additive gain. The global constraint says that values on opposite sides of inversion must come from the same wave. The Compass can exploit this relation without restoring every missing phase or fitting every prime.

The [plan](PLAN269.md) allowed a search over the existing 92 times. We selected grid indices **0 and 113** retrospectively after examining the synthetic packet. These correspond to $s=7$ and $s=7+98.31i$. No new sample was bought. The time pair is a witness for this data set. Discovery used more information than checking the answer.

The two readings differ by about **−0.0033457753** in natural log units. Their unknown common gain cancels. The conditional bounds with the infinite tail leave an open gap from approximately **−0.0111828585** to **+0.0049362327**. Seed 24 gives the nearest edge. There are 37 intervals below the observation and 39 above. Across all ten related synthetic columns, including two gain-shift controls, the closest pre-noise separation rounds down to **0.0078370831397**. The packet budget per reading is $9.5\times10^{-6}2^{-27}$. Even an allowance of 0.0039185415698 per reading would leave a strict exclusion for these fixed observations. This gives a sufficient tolerance, with no optimality claim.

With one reading and arbitrary common gain, any nonzero predicted magnitude can be shifted to agree. Two are enough here. [Exact differences and intervals](grade269.json)

## What survived the controls?

The [grader](grade269.py) first checks the synthetic data. It then evaluates the same two times on the 76 sealed finite Study 260 fits. These numerical controls are distinct from the synthetic packets. They inherit the [earlier archive regeneration caveat](STUDY268.md). They are not independently certified infinite waves.

| Check | Radius 68 gas | With infinite gas tail |
|---|---:|---:|
| Synthetic columns rejected at all 76 levels | 10/10 | 10/10 |
| Archived fits retained at their own level | 76/76 | 76/76 |
| Cyclic mismatches rejected | 75/76 | 75/76 |
| Other pairs still compatible with the contrast interval | 63 | 68 |
| Levels with only their recorded fit | 44 | 41 |
| Forced if each fit occurs once | 49 | 46 |
| Assignments respecting that inventory | 49,152 | 294,912 |

The last two rows are exploratory. [Two enumeration methods](inventory269.py) agree. Label columns by the known matching. Any different perfect matching decomposes into directed cycles, so only edges inside strongly connected components can occur. Enumerate each component separately. Independently process intervals by increasing upper endpoint, remembering used fits only while they can occur again. Both methods count assignments passing this **necessary interval test**. The counts neither exhibit that many waves nor prove an ambiguity between two genuine ones. The ten synthetic columns also share a baseline. They are controls, not ten independent populations.

## How the certificate works

For $a>b>0$, put $m=a^2+b^2$, $\theta=\arg(a+ib)$ and $\theta_0=\arg(2+i)$. Normalize the real spatial amplitude $W_{21}=1$. The order-64 observation before taking the logarithm is

$$
G_j=\sum_{a>b>0} W_{ab}
\frac{\sin(64\theta)}{\sin(64\theta_0)}
(m/5)^{-7/2-0.435ij}.
$$

The radius-68 version stops at $m=4624$. The full version includes the infinite remainder. The normalization removes common factors in the modulus. Actual phase differences are retained in the calculation.

### Model assumptions

Use the conditional Gaussian Hecke bounds from [the earlier finite model](STUDY257.md). Each real prime trace has magnitude at most 2 and the absolute conjugate trace difference at norm 5 is at least 0.2. A Gaussian prime power of exponent $k$ contributes a Chebyshev factor of magnitude at most $k+1$. Therefore a normalized difference obeys
$|W_{ab}|\le10d(a+ib)$, where $d=\prod(k+1)$ counts divisors up to units. Conjugation preserves the count. Our proof only needs this envelope. It permits independent variation of every other spatial coefficient inside the box, a relaxation of Hecke multiplicativity. The envelope is an assumption here. We make no universal temperedness or anchor claim.

### Pairing spatial points

For $P=(u,v,y)$, define $I(P)=P/(u^2+v^2+y^2)$. A genuine wave in this sector must satisfy $\psi(P)+\psi(I(P))=0$. In [De Clerck, Hartnoll and Yang, equations 29–32, 53–54 and 76](https://arxiv.org/pdf/2507.08788#page=10), its spatial terms, up to common factors, are

$$
y e^{\pi r/2}K_{ir}(2\pi\sqrt m\, y)
[\sin(2\pi a u)\sin(2\pi b v)-\sin(2\pi b u)\sin(2\pi a v)].
$$

The exponential is a common numerical rescaling. Unlike the test at the fixed point in Study 268, these equations compare **distinct** points. Use heights 0.52 and 0.61, radii $0.057k$ for $1\le k\le11$ and angles $(2i+1)\pi/112$ for $0\le i<14$. This gives 308 equations. No wave amplitudes at those points were purchased.

Call the retained real matrix $A$ and the complex gas row $b_j$. There are 283 first-octant modes through radius 28. For **any** complex vector $w$, write $v=b_j-wA$. Since $W_{21}=1$ and true paired values sum to zero,

$$
|G_j-v_{21}|
\le \sum_{(a,b)\ne(2,1)} |v_{ab}|\,\mathrm{cap}_{ab}
+\sum_i |w_i|\,\mathrm{fee}_i
+\mathrm{gas\ remainder}+\mathrm{rounding}.
$$

The [proposal](pair269.py) uses regularized least squares on the non-anchor columns and the high-precision radial evaluator. The [checker](spatial269.py) accepts arbitrary integer multipliers at scale $10^{12}$ and uses exact integer products. The proof requires no rank or solver optimality assumption. Each fee includes the omitted spatial terms, spectral drift and quantization. The two resulting disks give magnitude intervals by the triangle inequality. Subtract their outward-rounded logarithms and charge the sensor error twice. A disjoint interval suffices.

### Uniform bounds and rounding

* **Counting.** For primes of norm at least 5, $k+1\le(\sqrt5)^k$. The single prime over 2 contributes a ratio at most $3/2$ relative to $2^{k/2}$. Thus $10d\le15\sqrt m$. In the shell $h\le\sqrt m<h+1$ the eight reflected unit squares per mode are disjoint up to edges. Their union lies in the annulus between $h-1/\sqrt2$ and $h+1+1/\sqrt2$, giving at most $2h+1$ modes.
* **Gas.** Sum actual absolute caps between radii 28 and 68. Beyond that, use $|\sin(64\theta_0)|>0.98$ and integrate $(2h+1)h^{-6}$ from 67. The two respective allowances per magnitude are 0.0001042768778 and 0.0001067864345.
* **Spatial.** In the [bilateral Bessel integral](https://dlmf.nist.gov/10.32.E9) shift by $i(\pi/2-\alpha)$, $0<\alpha<\pi/2$. With $z=x\sin\alpha$ and $K^*=e^{\pi r/2}K_{ir}(x)$, the Gaussian bound $\cosh t\ge1+t^2/2$ gives
$$
|K^*|\le e^{51\alpha-z}\sqrt{\pi/(2z)},\qquad
|\partial_r K^*|\le e^{51\alpha-z}[\alpha\sqrt{\pi/(2z)}+1/z].
$$
  The second bound integrates the factor $\alpha+|t|$. Minimize the upper charge over five fixed shifts for each argument. Multiply by $10^{-7}$ for spectral uncertainty. For the omitted shells use $\alpha=1$, heights at least 0.52 and combined heights below 3. Include the entire shell at 28. Sum the geometric majorant of $90(2h+1)(h+1)e^{51-2\pi(0.52)h\sin1}$ using its decreasing successive ratios. The paired spatial tail costs at most 0.0000008320915 per equation.
* **Arithmetic.** Arb checks each kernel and basis entry at the seed before rounding at scale $Q=10^{13}$. An argument above 105 admits zero with less than one tick of error by the shifted bound. For rounded factors $L,K$, charge $|L|+|K|+1$ in product ticks. Round complex norms up using integer square roots. The checker charges both components of each rounded gas term and two extra ticks for the center. The contrast reader reversibly differences signed tape words, restores them modulo $2^{64}$ and checks their original bytes and hashes.

## Replay and limits

Use the Study 268 environment with python-flint 0.9.0 and Lean 4.35.0. The verifier reads the [frozen multipliers](pair269.json), recomputes the [disks](disks269.json) and rechecks the sealed evidence. The numerical search may round differently across machines. Its output is outside the trusted proof.

~~~sh
bash ../compass_cpu.sh verify269.py --check
bash ../compass_cpu.sh inventory269.py --check
bash ../compass_cpu.sh plot269.py --check
bash ../compass_cpu.sh ../../../../../FORMALGEN/cli.py audit ../precision_limits269 --strict --verify-lean
~~~

[Six Lean lemmas](CompassContrast269.lean) check the integer logic of a shared offset, two error charges, strict separation and rejection. [FormalGen](../precision_limits269/) links two receipts at four error budgets. The analytic implications and numerical enclosures are separate. [Four independent OpenCode reviews](delegate269.json) contributed checks and cautions.

**Next test.** Start with a packet generated from an independently enclosed admissible wave. Ask whether the boundary forces one answer or allows two distinct completions. That would separate identifying a real object from detecting an impossible observation. No existence, uniqueness or physical black-hole claim follows here.

Carrier: catalytic_tape
Geometry: common-gain differences and paired inversion on the odd Picard wave
Tape-native loop: subtract two borrowed integer observations, undo the subtraction, verify byte identity
Repro: bash ../compass_cpu.sh verify269.py --check
Hardware dependency: none
