# When exact intermediate answers cost more than the final guarantee

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh support262.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error

[Study 262](STUDY262.md) / [Finite error proof](FANPROOF262.md) /
[Exact support plan](BASIS262.md) / [Reduced instrument plan](CUT262.md)

![Complex displacement strips and the smaller measurement set](HEX262.png)

## Two precision requirements give different schedules

All observations here concern the analytic double-root challenge
at 139 adjustable split primes. The archived 76 levels had
already been graded. The linear calculation uses exact real
arithmetic and independent deterministic error bounds on each
reply. The nonlinear certificate uses an integer message, the
specific baseline and known gain. All indices start at zero.

| What needs to survive | Distinct times | Status |
| --- | ---: | --- |
| Original design | 10,240 | Already used for discovery |
| One optimal linear estimate | 139 | Necessary and sufficient |
| Ten simultaneous optimal linear estimates | 603 | Necessary and sufficient |
| Conditional midpoint diameter at most .000062025793 | 384 | Sufficient, cheapest in the tested library |

## Why 603 is exact for the linear task

Take $A$ and $L$ from the [perturbation proof](FANPROOF262.md).
The unknown vector has $\|v\|_\infty\le1$. A query of a
permitted row returns $z_j=A_jv+\eta_j$, $|\eta_j|\le1$.
Allow arbitrary computation and any deterministic adaptive
sequence of site choices, each reply a real number. Count
distinct sites. Repeated queries cannot force error cancellation.
Estimate the ten real forms $c_k^\top v$. These are the eight
projections of $L$ and the real and imaginary amplitude axes
divided by $10^9$. The requirement is to meet each individual
full-grid minimax error simultaneously. There is no trade between
outputs. No communication quantizer is assumed in this theorem.

For a given form, a solver suggested a set of 139 rows $B$
and a sign vector $s$. Rebuild the exact objects

$$
x=B^{-1}s,\qquad y=B^{-\top}c.
$$

[The interval checker](sites262.py) encloses the inverse,
both products and both objective values at 288-bit working
precision. It verifies all the following strict tests.

1. $B$ is nonsingular. All coordinates of $x$ have modulus
   strictly less than one.
2. Every row outside $B$ has $|A_jx|<1$.
3. Every signed multiplier $s_i y_i$ is strictly positive.

The returned estimate $y^\top z_B$ incurs error at most
$\|y\|_1$, since $B^\top y=c$. Both $x$ and $-x$ can
give zero on every sensor. Their objective values are
$\pm y^\top s=\pm\|y\|_1$. Thus this estimate attains the
best possible worst-case error even against the full grid.
The finite intervals verify properties of exact solutions.
Rounding the coefficients of a transmitted proof is a
separate operation.

**Necessity of each row.** Suppose the zero-reply path omits
row $i$ of $B$. Define $\delta>0$ as the least box or inactive
row slack. Set

$$
G=\frac{100}{99}\max_i\sum_p |(B^{-1})_{pi}|,\qquad
t=\delta/(2G),\qquad x'=x+t s_i B^{-1}e_i.
$$

The remaining active coordinates do not change. Each inactive
row and each coordinate change by at most $\delta/2$ since
$|A_{jp}|<100/99$. Both signs of $x'$ are legal and give
exactly the same zero transcript at every queried row. But
$c^\top x'=\|y\|_1+t|y_i|$. The original guarantee is now
impossible. This argument works on the realized path of any
adaptive deterministic policy. It uses two admissible worlds
for the challenged output. A single pair need not maximize
all ten errors at once.

The [full checks](sites262.json) verify all ten bases and
cover 1,390 individual deletions. The [public integer audit](support262.json)
gives a common positive loss above $6\cdot10^{-16}$ in the
normalized objective. This lower bound is tiny. Demanding
exact equality matters here. The cumulative unions of sites
contain 139, 187, 252, 381, 461, 527, 573, 584, 584 and 603
indices. Only site 221 belongs to all ten sets and 262 sites
belong to just one. Taking the union suffices by the ten
estimators and is necessary on the all-zero path.

[CompassSites](CompassSites.lean) checks the weighted error
inequality by induction, feasibility after a slack-limited
change, strict loss, the indistinguishable pair argument and
the necessity of a queried row given compatible witnesses.
The construction of those witnesses, interval inverses and
the reduction of adaptive behavior to a transcript are separate.

## Why the nonlinear midpoint can use fewer

Return to the known baseline, unit gain and finite log error.
The 603 sites are sufficient to recompute the nonlinear
diameter bound from the full set of ten signed prices.
This only uses the rows in those prices. No claim that the
remaining constraints are redundant is needed. Existing
full-grid indistinguishable waves supply a lower bound even
after rows are omitted.

For midpoint movement $d=L(W_v)$ in the complex plane each
price is a strip $|\Re(e^{-ik\pi/8}d)|\le b_k$. The first
proof used the widest strip and a uniform angle allowance.
The [reduced reader](cut262.py) uses the fact that different
directions have different bounds. Intersect any two or more
nonparallel strips. Their intersection is a bounded convex
polygon. Every point is a convex combination of vertices,
so the maximum norm is achieved at a vertex. Compute line
intersections in balls, omit vertices proven outside, and
reject uncertain membership. Central symmetry halves the
sign checks. Keep the two amplitude bounds for the
nonlinear remainder.

Among 247 subsets of directions, 131 meet the original
target under this rule. The cheapest retained subset uses
$0,3\pi/8,6\pi/8$ plus the two amplitude checks. Mask 73
was [sealed](cut262.json) before the separate message replay.
The six vertices give a maximum first-order movement bounded
by .000030639013. Including the logarithm remainder yields
a diameter no larger than .000061940583. The two adversarial
waves remain compatible at the selected times. The combined
bounds on the maximum possible separation are

$$
.000060275071\le D_{384}\le .000061940583.
$$

Returning the known double-zero center achieves worst-case
error at most .0000309702915 on this transcript. No estimate
can beat .0000301375355. With all 603 times the same polygon
method gives the stricter upper diameter .000060938501.
The smaller schedule was optimized for the frozen target,
so it does not preserve that subsequent improvement.
The count 384 is the size of a union of five sets of
measurement times. No group action relating it to the
four-port hypercube has been demonstrated.

## Bits, binding and replay

The first 603-site transport rejected a signed 32-bit
multiplier on the two amplitude axes. The largest absolute
integer was 6,159,825,235. The retried code uses signed
34-bit fields. The first attempt is retained at d09156e55.
Schedule, readings and proof for the fixed ten-form layout
occupy 107,600 bits after separate byte padding.

The [selected packet](wire262.json) has a self-describing
choice of axes under the agreed protocol. Its binary length
includes the signed prices and the association of each price
with its purchased row.

| Field | Bits |
| --- | ---: |
| Direction mask and number of sites | 18 |
| 384 ordered time indices at 14 bits | 5,376 |
| 695 price entries at 10 bits for the index and 34 for the multiplier | 30,580 |
| 384 readings at 63 bits | 24,192 |
| Final padding | 2 |
| Total | 60,168 |

This is 7,521 transmitted bytes and 10,368 site-depth units
versus 276,480 such units for the full grid. The full grid
alone occupies 645,120 bits at 63 bits per reading. Hex text,
hashes, test logs, shared model definitions, verification
software and receiver computation are outside the binary
message. The packet is a certificate for a specified baseline
transcript. The test used a prior full run to discover it.

[Read the packet](read262.py) in a fresh process from this
directory, with the dependencies of the main study.

~~~bash
python3 -B -c 'import json,sys; sys.stdout.buffer.write(bytes.fromhex(json.load(open("wire262.json"))["wire_hex"]))' |
  bash ../compass_cpu.sh read262.py --message
~~~

The reader needs the public model and the bytes. It checks
the selected baseline integers, recomputes the signed
residuals, prices every strip and both nonlinear contours,
and outputs the radius as the diameter numerator divided by
$2\cdot10^{12}$. It fails on a truncated message and on a
changed reading outside the baseline gate. The separate
process checks for attempts to open other Lab data or use
subprocesses. The [receipt](read262.json) records none.
This is a dependency check for the replay. The lower witness
and the search over schedules are separate experiments.
carrier: catalytic_tape
geometry: relative orientation across Gaussian split primes
tape-native loop: borrow the centered log packet, shift gain, project, undo and verify restoration
repro: bash ../compass_cpu.sh support262.py --check
hardware dependency: none
