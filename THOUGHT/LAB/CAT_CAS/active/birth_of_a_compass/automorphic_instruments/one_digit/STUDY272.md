# Study 272. Can arithmetic choose the geometry before the wave arrives?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify272.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose angular order and complex sites without wave calibration
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two signed coefficients on the archived odd Picard series
OFF-FRAME: arithmetic design and model-based sign checks only

**Yes for the two sign questions on these 76 numerical fits.** With no wave input the Compass chose angular order 40 and three complex sites on the line $\sigma=9$. It recovered both signs in 76 of 76 fits without added noise. At ±0.012 per natural log it guaranteed 53. Keeping its times and order and moving to $\sigma=7$ guaranteed 69, three more than the earlier instrument. That comparison was planned. Selecting it as the winner involved looking at the scores.

The geometry of information loss matters twice. Angular order changes how strongly a coefficient enters the signal. The real part suppresses interference and the signal together. Optimizing a sufficient bound against arbitrary interference can make a real signal unnecessarily faint.

![The two phase rotations and all 176 settings at those times](GEOMETRY272.png)

## What the designer knew

The [plan](PLAN272.md), [isolated designer](design272.py) and [instrument](design272.json) were committed together at **533099ab1** before evaluating this study. The designer imports only Python standard library modules and blocks file opens after importing them. The replay uses isolated Python without site packages or standard input and compares its output byte for byte. The selection sees the Gaussian arithmetic, normalization, coefficient envelope, target identities, legal measurement family, height budget and log noise. No spectra, coefficients, sign labels, fit scores or catalogue enter the designer.

The investigators already knew the archive and supplied the full-turn family motivated by [Study 271](STUDY271.md). This isolates the choice of order, real part, two multiples and sign decoder. The Compass did not invent the measurement model or discover the two targets. There are no new spectral bands, physical observations or independent populations.

### The arithmetic

Write $m=a^2+b^2$, $\rho_m=m/5$, $\theta_{ab}=\arg(a+ib)$ and $u_{ab}=\sin(k\theta_{ab})/\sin(k\theta_{21})$. With $a>b>0$, $W_{21}=1$ and real coefficients, set

$$
G_k(s)=\sum W_{ab} u_{ab}\rho_m^{-s/2},\qquad
D_j=\log |G_k(\sigma)|-\log |G_k(\sigma+it_j)|.
$$

A common additive gain on the logs cancels. For $j\in\{10,13\}$, let $\ell$ be the other norm. Put $t_j=4\pi n_j/\log\rho_\ell$. The other mode returns to its reference phase. Because no positive powers of $2$ and $13/5$ coincide, the target does not. Read the sign of $u_jD_j$, refusing ties. The reference at $t=0$ is shared. Sites are exact mathematical times. Displayed decimals are rounded.

| Target | Multiple | Imaginary time | Rotation modulo 360° | Signed weight at 9 | Read |
|---|---:|---:|---:|---:|---|
| $(3,1)$, norm 10 | 406 | 5339.492788 | 172.60° | −0.04419417 | Opposite of $D_{10}$ |
| $(3,2)$, norm 13 | 239 | 4332.936296 | 192.86° | +0.04534806 | Same as $D_{13}$ |

The identity $(2+i)(3+i)=5(1+i)$ gives $u_{31}=(-1)^{1+k/4}$. At order 40, $u_{32}=3.34147966\ldots$. Their absolute weights agree at $\sigma=2\log|u_{32}|/\log(13/10)=9.19648\ldots$. This explains the near balance at 9. The optimizer also charges leakage. It did not simply solve the equality.

### A sufficient bound without a fitted coefficient

Take **entropy is the boundary** as the working hypothesis. Here the boundary consists of all hidden series and errors compatible with the observations. The hypothetical design class imposes $|W_{ab}|\le\sqrt{\rho_m}$. The bound allows arbitrarily small targets. It does not assume a nonzero coefficient has a minimum size. Use $p=0.012$.

For one comparison write $G_0=A+x+f_0$ and $G_t=A+xe^{-i\phi}+f_t$. The real common baseline $A$ includes the other low mode. Set $x=wW_j$, $w=u_j\rho_j^{-\sigma/2}$, $|x|\le X=|w|\sqrt{\rho_j}$, and $a_0=1-Y$, $b_0=1+Y$ with $Y$ the analogous cap for the other mode. Thus $a_0\le A\le b_0$. For high directions let $B_m=|u_{ab}|\rho_m^{(1-\sigma)/2}$ and $\psi_m=t\log\rho_m/2$. Sum over directions, preserving multiplicity. Put

$$
F=\sum B_m,\qquad C=\sum B_m(1-\cos\psi_m),\qquad
E=\sum B_m(1-\cos(\psi_m-\phi)).
$$

Beyond $a=23$ the remaining $F$ is at most $5^{(\sigma-1)/2}23^{3-\sigma}/[(\sigma-3)|\sin(k\theta_{21})|]$ by summing at most $a$ directions with $m\ge a^2$ and integrating $a^{2-\sigma}$. Add twice this cost to each of $C,E$. Require $a_0>X+F$ to keep both magnitudes nonzero.

Let $\lambda=1-\cos\phi$, $\beta=\lambda-E/a_0$ and

$$
Q=b_0+X^2/a_0+(2-\lambda)X+2(1+X/a_0)F+F^2/a_0.
$$

Expand the squared magnitudes. The low-mode difference is $2Ax\lambda$. The two linear tail terms have absolute bounds $2AC$ and $2|x|E$. The squared tail difference costs at most $F^2$, since both squared norms lie in $[0,F^2]$. Therefore the difference oriented by $\mathrm{sign}(x)$ and divided by $2A$ is at least $|x|\beta-C-F^2/(2a_0)$. The sum divided by $2A$ is at most $Q$ by the triangle inequality. Difference over sum equals $\tanh D_j$. For $\beta>0$ the following is sufficient for sign recovery under all allowed errors,

$$
|W_j|>H_j=\frac{C+F^2/(2a_0)+\tanh(2p)Q}{|w|\beta}.
$$

This is a strict condition. Equality at a clean log difference of $2p$ can produce a measured zero. No prior probability or independence of the two contrasts is needed.

### Why this search was smaller

Minimize $\max(H_{10},H_{13})$ at each order and real part. Each threshold depends only on its own return multiple. Minimizing them independently attains the joint minimum even with shared noise, since the guarantee must hold for every error. This reduces **677 × 491 = 332,407** time pairs to **677 + 491 = 1,168** single comparisons per surviving setting.

The [independent Arb audit](audit272.py) computes angles via arctangents, groups equal frequencies after summing amplitude caps, and bounds the time factors in turns. Twenty-three settings failed the sufficient nonzero test. It checked **178,704** single comparisons across the other 153, verified the minimizing multiples and ordered all 153 scores. The winning thresholds were 0.485145566688 and 0.463558907618 rounded upward. A simultaneous magnitude above 0.486 suffices in the class. The runner-up, order 40 at 8, cost about 0.565633. Order 8 at 7 cost 0.745780 even with times optimized for this bound. These numbers bound amplitudes. They are not percentages.

## The wave test

[The grader](score272.py) evaluates the same 187 directions through Euclidean radius 23 for every finite series. [Four restored fits](first272.py) reproduce the old radius-18 entries exactly, and [the other 72](trials271.json) are the existing rational rows. The signs of the two fitted coefficients are the grading targets. The times are new evaluations of these models. For each pair there is one shared reference error. Correct means both signs survive every allowed error. Forced wrong means no common reference error even permits two weakly correct signs. All other outcomes stay open. The borrowed integer words were restored on all 1,216 separate gain and corner checks.

| Three readings on 76 fits | Both nominal | Guaranteed | Forced wrong | Open |
|---|---:|---:|---:|---:|
| Frozen, 40 at 9 | 76 | 53 | 0 | 23 |
| Earlier 271, 8 at 7 and earlier times | 76 | 66 | 0 | 10 |
| First returns at 40 and 9 | 71 | 45 | 2 | 29 |
| New times at 8 and 7 | 76 | 65 | 0 | 11 |
| Only order changed to 8 | 76 | 45 | 0 | 31 |
| Only real part changed to 7 | 76 | **69** | 0 | 7 |
| Earlier times at 40 and 9 | 75 | 55 | 0 | 21 |

On IDs 4 through 75 the corresponding frozen, earlier and real-part-control guarantees were **50, 62 and 65 of 72**. At 7 the new geometry adds IDs 20, 37 and 69 to the earlier guaranteed set, losing none. The shorter maximum imaginary time is 5339.49 versus 7496.33. Timing error and the cost of evaluating high angular orders have not been priced.

Only **35 of 76** finite series obey the design envelope on all retained coefficients. Just **13** also meet both sufficient amplitude thresholds. All 13 passed. The 53 guarantees come from direct evaluation of finite fits. The failure of 41 fits to obey the envelope limits its relevance as a population model.

The [retrospective grid](map272.json) at the frozen times has a unique highest guarantee count among settings with 76 nominal hits, order 40 at 7. Two settings at 4 gave 73 guarantees but just 74 nominal hits. This comparison did not choose the frozen instrument.

### Infinite series

For the same eight occupied and simple windows, IDs 4 through 11, use the [Study 271 proof](STUDY271.md#independent-full-wave-checks), including the common spectral chord, integer residuals and normalization bound $|W_{ab}|\le R\sqrt m/2$. The new probes do not rely on the hypothetical design envelope.

* [Frozen 9](windows272.py) bounds each real and imaginary part through radius 36, adds the remaining directions through first coordinate 96 with $m^{-4}$ and caps the rest by $1/(6\cdot96^6)$ times $R5^{9/2}/(2|\sin(40\theta_{21})|)$. **8/8 nominal, 3/8 with noise.**
* [Exploratory full-wave follow-up at 7](control272.py) uses the shared shell energy bound of Study 271. The far tail is scaled by $|\sin(8\theta_{21})/\sin(40\theta_{21})|$. **6/8 nominal, 5/8 with noise.** IDs 4 and 5 have nominal enclosures crossing zero. With noise ID 10 is open too. No forced errors were shown.

The eight-window checks include the infinite remainder of the mathematical series. The other 68 remain numerical fits. Individual angular channels have no asserted Euler product. The experiment makes no physical black-hole observation.

## What the noise can erase

For the reference plus one isolated target with absolute weight $z=|wW_j|<1$, compare $1+ze^{-i\phi}$ with $1-ze^{-i\phi}$. At every phase the absolute difference of their true log magnitudes is at most $\log((1+z)/(1-z))=2\operatorname{atanh}z$. When $z\le\tanh p$, their pointwise midpoint is a common allowed record for every time, even with equal gains. Conversely at phases zero and $\pi$ the log contrast separates the isolated alternatives when $z>\tanh p$. This is a sharp small-signal threshold in the isolated model with arbitrary phases. It is not an impossibility claim about waves carrying additional correlated information.

At 9 the corresponding coefficient floors are 0.271516 and 0.264607. In [the post-score diagnostic](map272.py), at least one isolated term was below this floor in 21 of the 23 unresolved cases. At 7 the two weights increase by factors of 2 and 2.6. The isolated test then picks out exactly the seven open IDs, 4, 5, 10, 24, 53, 62 and 75. This diagnostic uses target magnitudes. A blind observer has no access to those labels.

### Why every fourth column weakens

After seeing the grid we checked the angular return [independently](stripes272.py). The mismatch $3\pi-16\arctan(2/3)$ is only 0.016736304… radians. For orders $16r$ the numerator of the norm-13 angular weight therefore has magnitude $|\sin(r\cdot0.016736304\ldots)|$. Include the anchor denominator and the full envelope. At $\sigma=7$, exactly four allowed orders have **maximum isolated signal** below $\tanh(0.012)\simeq0.0119994$.

| Order | Isolated ceiling | Actual guaranteed pairs among 76 |
|---|---:|---:|
| 16 | 0.0010503 | 0 |
| 32 | 0.0024886 | 0 |
| 48 | 0.0109454 | 13 |
| 64 | 0.0038628 | 4 |

For norm 10 the factor has magnitude one for every order. Its isolated ceiling $2^{(1-\sigma)/2}$ drops below the threshold at integer $\sigma=14$. The model restrictions matter. A failed isolated test can coexist with correct answers on mixed fits outside the envelope.

## When a first sign chooses the instrument

This is a separate exploratory construction after the grid. Use just three nonzero coefficients,

$$
W_{21}=1,\qquad W_{31}=\pm239/5000,\qquad W_{32}=\pm1/40.
$$

All four series obey the design bound and have identical coefficient magnitudes. They are synthetic, with no assertion that they are Picard eigenwaves. The [planner and adversarial check](switch272.py) use the same two return times and the reference, 16 orders, $\sigma=4$, log error $p=0.012$ and one unknown log gain per order.

1. Read norm 13 at order 20. Either sign is reliable.
2. For a positive reply, reuse the reference and finish at order 20. Three logs.
3. For a negative reply, read a new reference and the norm-10 comparison at order 40. Four logs.

The minimum oriented margin exceeds 0.024097, just above the required 0.024. The only successful second orders in this two-stage search are 20 for positive and 40 for negative. Starting with norm 10 has no reliable single-order sign test. All 160 endpoint and gain checks pass.

### Why no fixed order can solve all four

Fix one allowed order and one real part $\sigma\ge4$. Allow arbitrarily many sites where at least one target returns exactly. Choose the sign of $W_{32}$ making its signed contribution $y$ positive. The norm-10 magnitude $x$ satisfies $x\le239/20000$ and the 16 exact angular ratios give $y<1/50$.

Compare the two alternatives with contributions $+x$ and $-x$. If norm 13 returns, the true log difference across worlds lies in $[-L_+,L_+]$ with $L_+=\log[(1+y+x)/(1+y-x)]$. If norm 10 returns, that difference lies in $[0,L_-]$ with $L_-=\log[(1-y+x)/(1-y-x)]$. Indeed the squared difference of the magnitudes in the second case is $4x(1+y\cos\psi)>0$, and the triangle inequality bounds the ratio by $1+2x/(1-y-x)$. The total spread is at most

$$
L_++L_-=\log\frac{(1+x)^2-y^2}{(1-x)^2-y^2}<0.047822<4p.
$$

The ratio increases with $x,y$ on these bounds. The code checks the endpoint against a rational lower bound for $e^{4p}$. Center the log differences with one unknown gain shift, then take midpoint observations. The resulting common record defeats every decoder at that order, even if the times are adaptive. This argument requires the stated return family.

More generally, two candidate records under a common unknown gain per block overlap iff within **each block** their difference has range at most $4p$. Necessity follows by subtracting two per-site error differences. Sufficiency follows by centering each range and taking midpoints.

### Four versus five

The fixed plan search tracks which of six world pairs have been separated. For each distinct order take no readings, any two sites or all three. A singleton is uninformative with its own free gain. Repeats cannot force a separation under worst-case errors. Taking the union of separation masks preserves exactly the information needed for the next order. The maximum numbers of pairs distinguished at budgets 0 through 5 are **0, 0, 4, 5, 5, 6**. Thus five fixed readings are necessary and sufficient.

No adaptive plan can guarantee three. Make each first observation at a new order identical across worlds using the free gain. The first repeated order must be selected before any distinguishing reply. Pick the bad pair for that order as above. Its common record can be translated to match the first reply. With at most three readings all other orders are singletons. Four is therefore optimal for the adaptive task. If the gains are tied across orders, **three fixed readings suffice**, and no pair of sites works on this menu. The gain assumption changes the cost.

The [unchanged synthetic rule](stress272.py) transferred poorly to the 76 fits. It used 266 logs in total and returned 60 nominally correct pairs. With error it had 59 guaranteed correct, 15 forced wrong and 2 open. The demonstration establishes a reason to choose a measurement conditionally. It gives no universal policy for the archive.

## Verification and next question

[Eight Lean lemmas](CompassArithmetic272.lean) cover the integer common-record criterion, strict margins, obstruction, separate minimization on integer costs and restoration. The [FormalGen pair](../precision_limits272/) checks four exact transfers of the spread and first strict tick. The analytic proof, optimization over real bounds, wave enclosures and finite planning arguments have different evidence. They are written mathematics and replayed computations. [Four OpenCode Go Flash reviews](delegate272.json) contributed checks on sign orientation, leakage, multiplicity and indistinguishability.

Use the Study 271 environment, Python 3.14, NumPy 2.5.1, python-flint 0.9.0, Pillow 13.0.0, Lean 4.35.0 and the Lab FormalGen checkout with managed disk Scratch. From this folder,

~~~sh
bash ../compass_cpu.sh -I -S -B design272.py | cmp - design272.json
bash ../compass_cpu.sh verify272.py --check --full
bash ../compass_cpu.sh stripes272.py --check
bash ../compass_cpu.sh plot272.py --check
bash ../compass_cpu.sh ../../../../../FORMALGEN/cli.py audit ../precision_limits272 --strict --verify-lean
~~~

The shorter check omits reconstruction of the four seed rows and the two new inversion runs. Both checks pin the prior wave inputs. For their original occupancy and simplicity checks see the full replay in [Study 271](STUDY271.md#replay).

**Next test.** Can a first measurement bound the target amplitudes well enough to select the real part without access to fitted coefficients? Charge every pilot log, allow an explicit refusal, and compare with the fixed 69/76 control at equal error. The synthetic sign rule alone already failed to transfer.

Carrier: catalytic_tape
Geometry: phase differences for two arithmetic directions
Tape-native loop: borrow log words, subtract the reference, read both signs and invert the subtraction
Repro: bash ../compass_cpu.sh verify272.py --check
Hardware dependency: none
