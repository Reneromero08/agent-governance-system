# Study 268. Which finite waves can extend to a global wave?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify268.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test whether indistinguishable finite waves extend to the odd Picard model
BRANCH_STATUS: OPEN
OFF_MOONSHOT: analytic calibration on the frozen radius-68 family and 76 existing levels
OFF-FRAME: tests compatibility without identifying a physical state

**A local tie can have one global answer. It can also have none.** Two tests on the existing Picard archive tell the difference. No new levels or bands were generated.

* **Extension.** The two synthetic waves behind the earlier finite precision limit share a prefix that violates odd inversion. Even allowing every higher coefficient to change within the specified growth bound, neither wave can extend to the proposed infinite model anywhere in the tested spectral interval. This removes that pair as evidence for an infinite limit. It leaves the finite result intact.
* **Identification.** Five archived seeds each admitted two fits at the first threshold. Of their 32 joint assignments, exactly one respects the inventory of 76 distinct fits. It recovers all 76 labels without a second inversion test. Corrupting one compulsory assignment leaves the same 32 local choices and zero legal assignments.

[Plan before the inversion run](PLAN268.md) · [Follow-up after one cyclic swap passed](RECHECK268.md) · [Verification](verify268.py)

## What the observer knows

Enter **entropy is the boundary** as the [Lab working rule](../../../../DIRECTION_LOCK.md#why). Specify the retained distinctions, the hidden ones, the allowed ways they can fit together and the question we want to answer. A question is settled if there is at least one admissible world and every such world gives the same answer. When there is no world, the premises need repair.

Here we can count the alternatives explicitly. For a nonempty finite set of possible assignments $A$, $\log_2 |A|$ measures Hartley information. The inventory removes five bits of choice. The experiment assigns no probabilities or thermal entropy. Its two applications of compatibility have different inputs and different conclusions.

## Which fit belongs to which seed?

![Five seeds have two options each. Three forced matches settle them all.](GLOBAL268.png)

For the planned comparison [archive268.py](archive268.py) uses the sealed [Study 260 fits](posterior260.json), reverses their $(m/5)^{-7/2}$ damping and compares against the 76 archived spectral parameters $r$. No fit was retrained. A fresh binary64 reconstruction failed the historical byte check before this test. The archived inputs are pinned and replayed. Reproducing their original generation byte for byte remains open.

The score is the absolute inversion residual divided by the sum of absolute individual terms. At $y=1$ and the prescribed $10^{-4}$ cutoff, **76/76** recorded matches passed, with maximum upper bound $1.45\times 10^{-10}$. Of 76 cyclically shifted matches, **75 failed**. Seed 54 also admitted fit 55. This is the planned result.

The subsequent [all-pairs comparison](binding268.py) is exploratory. It takes the coefficient rows without their identities, filters candidates, then opens the recorded identities to grade. Keep equality and unresolved intervals. No interval touched the cutoff. The lowest residual alone ranked the recorded fit first in all 76 rows. Ranking and ruling out every competitor are different tasks.

| Inversion scale $y$ | Candidate pairs evaluated at this step | Unwanted candidates left | Seeds with one option | Recorded fits retained |
|---|---:|---:|---:|---:|
| 1 | 5,776 | 5 | 71 | 76 |
| 33/32 | 10 | 4 | 72 | 76 |
| 9/8 | 8 | 1 | 75 | 76 |
| 5/4 | 2 | 0 | 76 | 76 |

The last three rows cost 20 further evaluations on stored coefficients. Only unresolved rows continued. No new physical readings were taken.

### How the same replies settle the assignment

The [inventory check](glue268.py) instead stops after the first row of the table. Five independent binary choices remain if fits can be reused. Require each fit to appear once. Seed 55 needs fit 55, so 54, 56 and 57 must each give up that alternative. Similarly, seed 70 blocks 27 and seed 61 blocks 62. Enumeration finds a single permitted assignment before opening the key.

* Remove row 55. Four distinct injective assignments survive.
* Remove row 61 or row 70 separately. Two survive in each case.
* Give row 61 the same compulsory choice as row 55. Every row still has a candidate, but no injective assignment exists.

These [controls](glue268.json) locate the useful prior. If duplication or missing records are plausible, charge the cost of establishing the inventory or use the extra scales. The assignment count applies to the thresholded archive. Passing these checks cannot establish the existence of an infinite automorphic wave.

## Can the two finite witnesses survive an infinite tail?

The [Study 266 pair](pin266.json) reappears in column 7 of [Study 267](off267.json), with its centered control in column 8. For each column both opposite witnesses agree with all 92 log-magnitude observations within the old error budget. The replay borrows their signed integer words, XORs the two vectors, finds the first differing norm, then reverses the operation and verifies byte equality. Both comparisons change 139 outer coordinates beginning at norm 2333.

The exact [common construction](boundary260.py) sets the conjugate norm-5 prime weights to $+1/10$ and $-1/10$ and the other low prime weights to zero, then uses the Hecke recurrence. Normalize $C_5=1$. **The whole prefix through norm 2312 is fixed**, including zeros. Only 12 entries are nonzero. Fixing those 12 while freeing the other low entries would change the problem.

Forget every coefficient above 2312, half the squared radius $68^2$. Allow independent real coefficients at *all* higher integer norms, even norms unavailable on this lattice, subject to

$$
|C_m|\le 10^6m^3\qquad(m>2312).
$$

This assumed envelope contains the finite outer box. We do not derive it for all automorphic forms in this normalization. Take real $28\le r\le51$, the outward-rounded hull of the 76 seeds. Require the odd order-64 gamma factors, reflection and cuspidal regularity for Mellin inversion. The test places no constraint on where the old zeros move.

### The complex plane supplies a necessary condition

Use the odd angular difference $L_{64}^-=(L_{64}-L_{-64})/2$ of the two Hecke branches. The Euler products belong to the individual branches. After removing a constant phase and normalizing, the completion takes the form

$$
\Lambda(s)=\pi^{-s}\Gamma\!\left(\frac{64+s+ir}{2}\right)
\Gamma\!\left(\frac{64+s-ir}{2}\right)\sum_m C_m m^{-s/2},
\qquad \Lambda(s)=-\Lambda(2-s).
$$

Here $s$ varies in the complex plane. The parameter $r$ labels the spectral level. See [De Clerck, Hartnoll and Yang, §4 and Appendix A](https://arxiv.org/pdf/2507.08788#page=17). For $m=|\mu|^2$, put

$$
B(y)=y^{65}\sum_m C_m (m/125)^{32} K_{ir}(2\pi\sqrt m\,y).
$$

The [Mellin transform of the Bessel kernel](https://dlmf.nist.gov/10.43.E19) gives
$\int_0^\infty B(y)y^{s-1}\,dy/y=\pi^{-64}\Lambda(s)/(4\cdot125^{32})$,
first in the region of absolute convergence. With the stated continuation and decay, inversion gives $B(y)+B(1/y)=0$. Equivalently take the leading angular coefficient at the axis in the order-64 wave, dividing by $\sin^{64}\vartheta$ and taking $\vartheta\to0$. At the fixed point we only need **$B(1)=0$**.

### First bound, with a choice of scale

[The interval calculation](invert268.py) divides the range of $r$ into 23 closed unit intervals. In each, maximize a lower bound on the absolute retained sum minus the tail, divided by an upper bound on total absolute mass including the tail. Evaluate the pair $y,1/y$ once each, counting $1$ only once. No observed zero enters the selection.

All **23/23** intervals exclude zero. The smallest selected score is at least **0.461522493591**. The selected absolute residual exceeds the entire permitted tail by a factor of at least $10^{21}$ in each interval. The selector chose 1 four times, 33/32 once and 9/8 eighteen times. The single fixed choice **1 also excludes all 23**. No adaptive advantage is required for this family. [Interval records](invert268.json)

To reproduce the enclosures, start from the [Bessel integral](https://dlmf.nist.gov/10.32.E9). For $x\ge r$ the decaying solution $u_r(t)=K_{ir}(e^t)$ obeys $u_r''=(e^{2t}-r^2)u_r$. Its positive decaying asymptote and convexity keep it positive back to the turning point. For $0\le a<b\le x$, the Wronskian $W=u_b'u_a-u_bu_a'$ has $W'=(a^2-b^2)u_bu_a<0$ and tends to zero, so $W>0$. The ratio $u_b/u_a$ increases to one. Arb endpoint values therefore enclose the full interval in order. Else shift the bilateral integral up by $i$ to bound the magnitude by $e^{-a}K_0(x\cos 1)$ on $[a,b]$.

For the high tail use $|K_{ir}(x)|\le e^{-x}\sqrt{\pi/(2x)}$ from $\cosh u\ge1+u^2/2$. For $h=\lfloor\sqrt m\rfloor\ge48$ the whole shell costs at most
$10^6y^{65}(2h+1)(h+1)^{70}e^{-2\pi hy}/125^{32}$.
Include the first shell in full and sum a geometric majorant from its decreasing successive ratios. The code rescales terms by $10^{40}$.

### Second bound, with no Bessel evaluations

[An independent kernel estimate](integral268.py) uses only $y=1$. Give credit solely to the positive terms at norms 80 and 125. Charge all others against them. For either positive term, $x=2\pi\sqrt m>51$. Shift the contour by $id$ with $d=\arcsin(r/x)$ and put $A=\sqrt{x^2-r^2}$. This gives

$$
K_{ir}(x)=e^{-A-rd}\int_0^\infty e^{-A(\cosh u-1)}
\cos\big(r(\sinh u-u)\big)\,du.
$$

On $[a,b]$, $A$ decreases and $(A+rd)'=d$. Bound the integral below on $[0,h]$, $h=1/8$, by $h e^{-A_a(\cosh h-1)}(1-b^2(\sinh h-h)^2/2)$. The integrand stays nonnegative through $t=0.3$. Charge the remainder at most $e^{-A_b t^2/2}/(A_b t)$, then multiply by the lower prefactor. For every adverse low term use $e^{-x\cos d-ad}\sqrt{\pi/(2x\cos d)}$ with $d=\arcsin(a/x)$ if $a<x$ and $d=1$ otherwise.

For the high tail integrate the decreasing majorant from $48^2$, substitute $u=\sqrt m$ and use $\log(u/48)\le(u-48)/48$. The total is at most
$2\cdot10^6\,48^{71}e^{-96\pi}/(125^{32}(2\pi-71/48))<10^{-43}$.
In units of $10^{-43}$ the weakest interval $[50,51]$ retains **2239 − 28 − 1 = 2210** after adverse terms and tail. [All 23 budgets](integral268.json)

### Why testing zero symmetry was insufficient

The retrospective [reflection audit](archive268.json) maps the 417 stored finite zeros to $2-\bar s$. Twelve mirrors leave the checked rectangle. All 405 inside are absent, with misses on every level. The two radius-0.2 disks at $0.75+10i$ and $1.25+10i$ in the synthetic control have counts 2 and 0. A continuation could move those zeros. The inversion argument avoids any premise that they persist.

**What remains open.** Another prefix might fit the same 92 readings. Excluding the shared prefix gives no decision between those alternatives, no universal precision threshold and no claim about other completions or unbounded $r$. The next test is to let the low coefficients move within the measurements and ask for an admissible pair giving different answers. A surviving candidate would still need an existence argument.

## Verification and custody

Run from this directory with the Lab Python environment, python-flint 0.9.0, FormalGen and Lean 4.35.0 available.

~~~sh
bash ../compass_cpu.sh verify268.py --check
bash ../compass_cpu.sh plot268.py --check
~~~

[Five Lean lemmas](CompassBoundary268.lean) cover integer tail charges, strict exclusion and the forced and impossible assignment rules. [Two linked FormalGen receipts](../precision_limits268/) check the integer transfers for all 23 cells. Python and Arb check the numerical inequalities. The analytic derivations above and the hypotheses on the completion are outside the Lean proof. [Four OpenCode reviews](delegate268.json) informed the design. In particular we discarded an unsupported claim that the two conjugate-prime traces must agree.

Carrier: catalytic_tape
Geometry: intersection of angular inversion constraints and assignment constraints on separate inputs
Tape-native loop: borrow the two signed vectors, reveal differing coordinates, reverse XOR and require exact restoration
Repro: bash ../compass_cpu.sh verify268.py --check
Hardware dependency: none
