# The same correction crosses two different boundaries

FRAME: readout
OFF-FRAME: retrospective numerical audit of archived CatOS precision interventions
CARRIER: software_orbit
REPRO: bash phase_slabs.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test whether a discovered probe gives a coordinate of a shared decision region
BRANCH_STATUS: OPEN
OFF_MOONSHOT: model access for an external audit, no new controller or installed changes

Research-Gate: diagnostic theory and frozen archive check only. STOP_LOCAL_TUNING stands for compass-counterfactual/101 and 102. No new controller, no new score and no installation.

**The original search treated a patch as a list of entries. Its effects are better described here by a vector of distances to rounding boundaries.** A single restored weight can move the vector toward one constraint and away from another. This is directly testable on the four stored patches below.

[Audit design](PHASE_SLABS_CHECK.md) · [Raw records](recast_records.json) · [Computed coordinates](phase_normals.json) · [Full counts, controls and witnesses](phase_slabs.json) · [Original result](recast.md)

## Four actual patches rule out any fixed additive score

![Two identical translations enter and leave the allowed region on different sides](phase_reversal.png)

On analytic sender 279102, use the weight at zero-based index [4,1] of the final linear layer. It is entry 146 among the 217 state values changed by export. Restore it from 0.11423685401678085 to 0.11423685648538298. Each pair below differs in exactly this one bit. The identifiers index the paid query lists from zero.

| Background | Before | After | Verdict over the 31 visible inputs |
|---|---|---|---|
| A | learn[42], 184 restorations | learn[52], 185 | Only row 19 fails → all pass |
| B | cold[62], 168 restorations | shuffle[62], 169 | All pass → only row 26 fails |

[Native replay](phase_witness.py) remounts both generations, reconstructs each patch separately, runs the original V4 forward and inverse, and checks the outputs. The first correction removes five one-tick coordinate differences. The second creates two. All four local inversions succeed.

Let $e$ be the bit for entry 146 and suppose a higher weighted sum means a passing patch. Moving $A$ to $A+e$ requires $w_{146}>0$. Moving $B$ to $B+e$ requires $w_{146}<0$. **No affine threshold of the individual restoration bits can do both.** This also rules out monotonicity in the number or inclusion of restored entries. A nonlinear scalar or a threshold on interactions is outside this claim.

The proof is independent of the projection. More generally the passing pair and the failing pair have the same coordinatewise sum, so their convex hulls intersect. The arithmetic checker verifies such four-point certificates on senders 278102, 279102 and 282102. The detailed example uses observations from three methods. The learned arm supplied the first pair. The contradiction uses the controls as well.

## Where the polytope comes from

For a job $j$, [the archived Compass instrument](faultline.md) picked a conditioning input at which original and exported answers differed. It found 94 such points on 96 visible jobs. The remaining two used the last paired interior input. Let $q_j$ be the original scalar shear update closest to a half tick at this location, with the original integer trajectory held fixed. This choice and the following math are mine. The original controller could see terminal answers only.

Let $\theta$ be the original FP64 state, $\delta$ the exported state minus the original, and $x_i$ equal 1 if entry $i$ is still rounded. Include buffers. Compute once per job

$$
H_{ji}=\delta_i\,\partial_i q_j(\theta),\qquad z=Hx.
$$

For every row $r$ of this job, inspect the **same** shear and coordinate on the original path at the row's input. Call that value $u_r$ in tick units and its rounded value $n_r$. Predict the row passes exactly when

$$
n_r-\tfrac12-u_r\ \le z_j \le\ n_r+\tfrac12-u_r.
$$

Exclude half-tick endpoints when $n_r$ is odd. Intersect these bounds within each job. Relaxing $x$ to $[0,1]^K$ gives a linear image of a cube, a zonotope, clipped by the allowed box in $z$. Its closure is a polytope. Actual patches occupy a discrete subset. The matrix depends on the model and the chosen inputs. Eight coordinates come from the eight visible jobs by construction. They had rank eight in every model. This is a sufficient representation on the archive, with no claim of universal dimension eight.

In the figure the shift in millionths of a tick is $(+0.4360,+1.7122)$ in jobs 4 and 6. The job 4 lower edge is $-6.2838$ and the job 6 upper edge is $+2.0592$. A goes from $-6.5791$ to $-6.1430$ on the first axis. B goes from $+1.2987$ to $+3.0109$ on the second. Identical motion has opposite value because the active boundaries differ.

## Does the archive require higher dimension?

Use only the logged pass/fail labels. On sender 273102 the responses for rows 2, 14, 18, 22 and 26 realize **all 32 binary patterns**. Four senders admit five such rows, the other eight admit four among the selected anchors. The learned arm alone realizes all eight patterns for a triple in every sender. These are post hoc existence witnesses, never a claim about the frequency of patterns in a population.

Suppose each row can be read by one affine threshold in $d$ shared coordinates. For a finite dataset a tie convention can be absorbed by slightly moving the threshold toward the strict side without changing any labels. If $d<5$ the five affine scores satisfy a nonzero affine relation. After multiplying that relation by a sign so its constant is nonnegative, choose the signs of all scores with nonzero coefficients to oppose their respective coefficients. The sum would be negative, which is impossible. All 32 signs therefore require $d\ge5$. In the supplied projection each row can bind on at most one side since the total range of each displacement is less than one tick. The exact checker verifies this fact.

**On four senders, individual affine readouts require at least five shared dimensions, and eight suffice.** This lower bound allows arbitrary encoding of the patch into the shared coordinates. It does not apply to nonlinear readouts, recovery of the overall pass bit alone, or knowledge in general.

## What survived falsification

The [fixed calculation](phase_slabs.py) uses the exact weights on both sides of export and the original path. The fitted parameter count is zero. No tested hybrid response enters a gradient. Probe selection and the choice of which patches to evaluate already depend on prior experimental observations. This is retrospective.

| Readout over 11,235 distinct within-sender queries | Wrong row decisions / 343,386 | Wrong complete masks / 11,235 |
|---|---:|---:|
| One direction at the chosen probe per job | **0** | **0** |
| Independent direction at every input | **0** | **0** |
| One direction at the fixed midpoint | 34,784 | 9,229 |
| Rotate coefficients by half the state width | 43,641 | 10,837 |
| Always predict the original answer | 35,779 | 9,269 |

All 98 same-mask conflicts from 102 were reproduced at all four corners. The 156 sealed method submissions on the four later jobs per sender also matched all 2,379 row decisions, including 203 failures. There are only 99 distinct within-sender later patches. This uses four **new normals** at those jobs' own probes. The first eight coordinates did not forecast a new task unaided. On the older [101 archive](faultline_records.json), 1,136 intermediate precision requests from the learned policy and 1,355 from fixed delayed full-vector bisection also matched, with possible overlap. The fixed method exposes these boundaries too.

The eight-direction calculation reuses gradients across inputs but still needs the original offsets. The direct comparator tied it. This audit ran the controls together and measured no speed or cost advantage. The integer proof treats the stored floating coefficients as exact rationals. It proves agreement on the named archive and rank of those matrices. It does not bound the nonlinear remainder for every unobserved patch. Another shear near a half tick, an intervening path change or cancellation could invalidate the geometric readout.

**Attribution.** The Compass made the probes and issued conditional interventions. I built the geometric readout with additional access. The strongest evidence for a change of research direction is that retaining only failures loses the signed distances and that assigning an intrinsic repair value to each entry is provably insufficient here. A simple deletion baseline can still succeed using direct feedback. The result establishes neither autonomous discovery of the map nor superiority to deletion.

## Reproduce

Run from this directory. The first command needs only Python's standard library and the committed data. Add the argument **witness** for one stored mask per five-bit pattern on 273102. The others use the Lab Python environment or system Matplotlib for the picture.

~~~bash
python3 -B phase_certificate.py
root=$(git rev-parse --show-toplevel)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$root/.venv-linux/bin/python" -B phase_witness.py
bash phase_slabs.sh
"$root/.venv-linux/bin/python" -B phase_export.py
python3 -B phase_plot.py
~~~

[Integer checker](phase_certificate.py) · [Export code](phase_export.py) · [Plot source](phase_plot.py). The export verifies each matrix against the original audit digest. The checker uses a separate integer sum, exact rank elimination and bitwise comparisons. All commands read the archived evidence without submitting any new patch.
