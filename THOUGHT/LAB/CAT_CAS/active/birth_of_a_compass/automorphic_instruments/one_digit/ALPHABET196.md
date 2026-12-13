# Which parts of a one-bit result transfer to larger alphabets?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B alphabet196.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

A secondary study on the [frozen questions](t196_questions.json).
Every one of the 14 ambiguous packets has a full sensor dual
with weight exactly one half. Inspection of its two rows shows
they are negatives of each other. Their restriction to the 26
nuisance columns has 13 zero entries in every case. This plan
precedes optimization of the centers of the widest intervals.
Use no reference answers. Keep the original predictions intact.

Let $L,U$ be the attained extremes of the scalar target, $W=U-L$,
and $G$ the greatest target gap possible with exactly matching
sensor readings. Suppose the sensor may send one of $m$ symbols.
The observer must return a single number. Let $D_m$ be twice
the smallest worst absolute error. We will test equality in

$$ D_m \le G+(W-G)/m. $$

For a compact convex joint set, equality should hold exactly
when **the widest intervals occur in the right places**. Find
the smallest and largest centers $A,B$ among all intervals of
width $G$ at fixed readings. The necessary and sufficient test
we propose for $m\ge2$ is

$$ A\le L+G/2+(W-G)/m,\qquad B\ge U-G/2-(W-G)/m. $$

Evaluate the two inequalities by exact rational comparisons for
all 14 ambiguous packets. Predict every packet passes at two,
some pass at three, and at least one fails by eight. Report
the largest integer alphabet passing, allowing infinity. Count
an unresolved calculation separately. Derive the criterion
and give an explicit counterexample to unconditional equality
for all $m$. These predictions concern the conditional linear
model of the sensor with twelve inputs.

## Reduction of the optimization

Write a pair with the same first twelve readings as its mean
plus and minus a half-difference. Only the nuisance errors can
differ. Double the first row of the mixed dual to obtain
$\lambda$ normalized by $X^T\lambda=e_3$. Its absolute costs
on the nuisance errors sum to $G/2$ when attained. Use equality
to fix each nonzero-cost error in the half-difference at its
opposing sign. Use the 13 free columns together with $X$ to
solve for the remaining differences. Check uniqueness,
feasibility, the joint equations and agreement with the
previous optimal binary diameter.

If the nuisance half-differences are $d_j$, their mean errors
now have bounds $1-|d_j|$. The first twelve coordinates retain
their full ranges. Compute both endpoints for the mean target
on this smaller box by exact primal and dual equality. Verify
that the results can be lifted to both original copies. Those
two endpoints test the full infinite family of integer
alphabets, assuming the criterion holds.

carrier: catalytic_tape
geometry: attainable centers of the widest conditional intervals
tape-native loop: borrow, restore, recover exact centers, test the alphabet criterion
repro: python3 -B alphabet196.py --check
hardware dependency: none
