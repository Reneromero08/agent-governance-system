# How a rejected fit can tell the Compass where to look

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh guard216.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

Two failures occurred in the [216–218 experiment](BAND216.md).
One detector missed a state and the reader abstained twice.
The reference value near 217.533198 occurred in both failures.
The two diagnostics used different inputs. No reference value
went to the reader.

## Transfer between detectors

The [second projection](t216_pencil.json) placed its nearest
candidate about .000098504 from the first grid's accepted
value, or 1.31339 times the allowed half-window of .000075.
It rejected that proposal on the interpolated residual. In
the [transfer test](PENCIL216.md) the first grid sent only
its spectral parameter to the second grid. The latter refined
the parameter and accepted it with residual below
$4.91\times10^{-11}$ and Hecke error below $2.85\times10^{-11}$.

Two independent reruns of the second projection also restored
coverage. Changing the seed to 538183 at 800 cells produced
78 proposals. Keeping seed 538182 and using 1,600 cells
produced 76 proposals. Both recovered 34 pairings with no
lost states or flags. This locates a failure to propose a
usable candidate. The original paired coverage test stays
failed. Shared model assumptions could hide common misses.

## What the reader could do with no such message

On [each exhausted search](JUMP216.md), take the path with
the smallest terminal defect among paths with nine consecutive
edge alarms. Write the last three defects as $a,b,c$ at steps
$-2,-1,0$ in the direction of travel. Let

$$
D=a-2b+c,\qquad h=(b-c)/D-1/2.
$$

Require $a>b>c$, positive $D$, consistent displacements of
magnitude .01 to within $10^{-7}$, $0<h\le 8$ and an in-domain
center. Try one fit at the extrapolated vertex. Keep the
original acceptance tests. This [supplement](t216_jump.json)
was fixed after inspecting the path failures. It left the
primary forecasts unchanged.

| Packet | Catalogue index | Center error, at most | Fourth-zero error, at most |
|---|---:|---:|---:|
| 12 | 25 | .004077 | .00001763 |
| 26 | 24 | .00003044 | .00001098 |

Both recovered states passed the [assignment](t216_jump_matches.json),
[count and fourth checks](t216_results.json), dense gas test
and weight test through 157. All previous matches survived.
Neither had a successful product on the ten-cutoff menu.

## When can one search window be enough?

Assume a quadratic with curvature $k>0$, arbitrary offset
and minimum at forward position $t\ge0$. Allow independent
additive discrepancies at the three samples, each bounded
by $e\ge0$. Suppose $D>4e$. Then the exact feasible set is

$$
D|t-h|\le 4e(t+1),\qquad
\max\left(0,\frac{Dh-4e}{D+4e}\right)
\le t\le \frac{Dh+4e}{D-4e}.
$$

The two descriptions are equivalent. Taking differences
eliminates the offset. For necessity, bound the three error
terms in those differences. For sufficiency choose
$u=D(t-h)/(4(t+1))$, discrepancies $(u,-u,u)$ and curvature
$D-4u$. The offset can then reproduce the last sample.
[EdgeWindow.lean](EdgeWindow.lean) proves these rational
claims. The closed feasible interval fits in one **open**
window of radius $R$ exactly when its width is strictly
less than $2R$. Its midpoint minimizes the worst distance.
The general Lean window lemma uses a nonnegative left
endpoint before clipping.

With the trial scale $e=D/40$, positive $h$ and unit search
radius, the endpoints are $\max(0,(10h-1)/11)$ and
$(10h+1)/9$. The upper endpoint is $(h+1)/9$ steps beyond
the vertex. For $h\ge .1$ the width is $20(h+1)/99$.
[EdgeGuard.lean](EdgeGuard.lean) proves three implications
in both directions, including the clipped case.

| Center | Covers every allowed location exactly when |
|---|---|
| Vertex $h$ | $h<8$ |
| Midpoint | $h<8.9$ |
| Some center exists | $h<8.9$ |

At $h=8$ the feasible endpoint 9 sits on the excluded
edge of the vertex window. At $h=8.9$ the interval is
$[8,10]$ and no open unit-radius window suffices. The
original reader uses $h\le8$. Its boundary therefore has
no strict guarantee at the vertex. The proof assumes equal
steps in exact units. Small discrepancies in physical step
size, rounding of the center, domain endpoints and validity
of the local model need separate checks. Even a perfect
center cannot guarantee the rank and Hecke tests.

## What happened on the stored paths?

The [retrospective check](CURVE216.md) collected 70 overlapping
triples from 11 packets across the panels starting at 210,
212, 214 and 216. The guard admitted 30 windows. All 30
intervals covered both reference locations, contradicting
the prediction of at least one miss. Only 11 first eligible
windows contributed distinct first tries. The
[one-call replay](t216_center.json) compared actual local fits,
requiring acceptance and errors below .001 on both references.

| First eligible per path | Paths | Continue from edge | Vertex | Midpoint |
|---|---:|---:|---:|---:|
| Retained | 11 | 4 | 11 | 11 |
| Additional after removing the eight-step cap | 5 | 0 | 1 | 1 |

No wrong acceptance occurred. Removing that cap added 33
windows on just two packets. Of these, 32 were too wide
for a single open window and only 16 covered both reference
locations. Thus the empirical discrepancy assumption itself
can fail. The [exact threshold replay](t216_guard.json) admits
30 of the 63 otherwise eligible windows at the vertex and
31 at the midpoint. The extra one was on packet 12 at
$h\approx8.64990$. This is a difference in allowable search
centers on archived paths. It provides no extra state or
independent prospective test.

See the [replay guide](REPLAY216.md) for the chronology and
the [next protocol](TRANSFER218.md) for the fresh test.

carrier: catalytic_tape
geometry: a sharp conditional radius for finding a forward minimum from three rejected fits
tape-native loop: borrow, restore, infer the weights and test withheld readings
repro: bash ../compass_cpu.sh guard216.py --check
hardware dependency: none
