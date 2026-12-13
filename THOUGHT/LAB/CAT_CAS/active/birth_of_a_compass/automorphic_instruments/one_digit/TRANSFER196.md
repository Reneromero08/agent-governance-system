# Does the Compass know which prime answers it can guarantee?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score196.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

This is a prospective test on $196\le r<198$. It follows the
[194–196 study](BAND194.md). Keep the same data access, numerical
tolerances and 17 reflection equations. Freeze this document
before constructing the panel. Grade every accepted candidate.

## Stages in order

1. Translate [both searches](catalogue194.py) by two. Keep the
   same two collocation grids, projected matrix pencils, scalar
   search, refinements and union. Save all rejects and warnings.
   Predict at least ten admissions and that matrix covers scalar.
   This does not establish completeness.
2. Supply only the twelve labeled weights through 37 in shuffled
   packets of integer millionths. Search 8 through 198 using the
   [moving half-width](MOVING.md) and ±228 for the local correction.
   No band floor, identities, true parameters, other prime values,
   sensor answers or waves. Keep raw values and charge all global
   products. Predict at least 35% fewer than full width at the
   same trials.
3. Retain that original forecast. In parallel apply the unchanged
   [shared error fit](SHARED194.md) at those sites and predict
   the weights at 41, 43 and 47 and the corrected parameter
   $r+\delta r$. Use those four values for a second wave. Clip
   only in wave reconstruction. Predict both arms recover all
   three raw weights to .01, identify every state and pass each
   independent fourth to .001. Predict the shared fit reaches
   .003 at 47 in every case and reduces mean squared error at
   least fourfold there. Report the second grid as primary, check
   the first separately.
4. **Before seeing reference values**, use [the same box](BOX194.md)
   with the original moving fit to compute rational extrema at
   each hidden prime. Predict all three intervals contain both
   grids everywhere, all half-widths are at most .01 and at
   least one but fewer than all packets guarantee .003 at 47.
   Check simultaneous reference feasibility on each grid by
   rebuilding all equations with the measured rounding errors.
   Compare against the Euclidean unit ball. We expect at least
   one failure of joint ball feasibility.
5. At .003 test [every single-prime bit](BIT194.md) for each
   unresolved packet. Use the smallest successful prime for the
   adaptive policy. Compare with prime 2 and the best single
   fixed prime in hindsight. Also test one bit computed from
   several readings as specified below. Predict adaptive beats
   best fixed, and mixed beats adaptive. Count each unresolved
   test separately. In scoring, actually answer the frozen
   questions from both grids. Report any wrong certificate,
   differences of replies, and actual measurements per sensor.
   Give an unneeded question cost zero. No feedback to either
   wave arm.
6. Freeze point forecasts, signs at 41 and 43, the bin at 41,
   both triple forecasts and uncertainty decisions. Predict the
   shared fit gets both signs and the bin right everywhere. Also
   predict each box determines both signs. Report when the full
   interval crosses a bin edge. Under the [independent tail
   assumption](COMPLEX194.md) test if all three interval midpoints
   qualify for the .01 theorem at factor 1.004. This is conditional
   on true membership. It does not certify analytic continuation.
7. Only then construct the independent shuffled wave triples
   using the six-place seeds. Match by reciprocal unique nearest
   neighbors in maximum norm at .03. Commit those matches before
   isolating fourth roots. Preserve all short lists and unmatched
   packets. Run the two original PARI/GP quadratures through term
   47. Require ordered positive roots, mesh agreement to .000001
   and agreement of the comparison triples within .001, and
   report all faults. Audit finite wave counts. Score against
   the second direct integration. No retrospective substitution.

## A sensor with more local information

For the same linear feasible set let $L,U$ bound weight 47,
$W=U-L$, and let $v$ be the vector of exact rounding errors on
the twelve supplied primes. This sensor sees more precise data
than the observer. It sends one bit. We charge communication
and number of coordinates accessed separately. Assume its
linear threshold can be specified from the public packet.

For two compatible solutions with the same $v$ and scalar
targets $x,y$, maximize $\min(x-L,U-y)$. Equivalently maximize
$x-L$ under $x+y=L+U$. If the two terms differ, mix both
solutions with the same feasible endpoint on the appropriate
side until they agree. The smaller term cannot decrease.
This uses convexity and attainment. Call the maximum $D$.

No one bit can guarantee error below $D/2$. The extremes would
need different replies and a common reading would conflict with
both choices by the [binary criterion](Binary.lean). For an upper
bound seek an exact dual of the two-copy linear program.
It gives affine bounds $a(v)\ge\alpha(x-L)$ and
$b(v)\ge(1-\alpha)(U-y)$ with $a(v)+b(v)\le D$.
If $D<W$ both weights are positive. Evaluate the two bounds
on the same upper or lower solution to see this. Send the lower
bit if $a(v)\le\alpha D$ and return $L+D/2$ or $U-D/2$.
If $D=W$, use the midpoint.

When $D\le.006$, try reducing sensor access. If the two dual
rows have coefficients $u_j,v_j$ on a shared coordinate, the
cost of allowing the two copies independent errors there is
$|u_j|+|v_j|-|u_j+v_j|$. Retain the fewest largest costs
(tie by increasing prime) that keep the new bound at most
.006. Recompute both affine bounds and use the new diameter.
This is a sufficient construction for a fixed dual. It need
not find a globally smallest sensor. Report both the full
and reduced policies. Include numerical failures explicitly.
Only exact primal and dual equality establishes an optimum.

carrier: catalytic_tape
geometry: affine separation of indistinguishable pairs in a shared linear error model
tape-native loop: borrow, restore, forecast both waves and the questions, check both grids
repro: python3 -B score196.py --check
hardware dependency: none
