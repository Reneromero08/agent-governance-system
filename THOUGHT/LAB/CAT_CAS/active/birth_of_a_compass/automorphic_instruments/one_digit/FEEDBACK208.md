# Can an uncertain next weight improve an earlier one?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B feedback208.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

## Status

This is a diagnostic on already graded states. I saw that the
[late four readings](FOUR208.md) put 103 within .03 for 16/33
and that the [fifth](t208_fifth.json) estimated 107 within
.10 for 9/33, with maximum error about .335. I have not computed
the corrected errors. This does not change the original scores.

## Two rules and a matched control

For a given target among 89, 97, 101, 103, let $a$ be its
error row among the four estimates. The fifth residual $d$
has response row $g$. In the shared-box model, $a z$ is the
old error and $g z=d$ for one vector with $|z_j|\le1$.
Use only the sealed estimates, residual and response rows to
subtract $w d$ from the old estimate.

* Choose $w=a_j/g_j$ for the column $j$ of 107. This subtracts
  the predicted effect of 107. Zero gain is an abstention.
* Use the lower weighted median of $a_j/g_j$ over all nonzero
  gains, with weights $|g_j|$. If all gains vanish use zero.
  For every row give a rational vector in the box attaining
  the corrected radius with zero residual. This certificate
  must rule out any narrower uniform error bound.
* Reverse the sign of the 107 correction.

Check all three existing references and keep every packet.
Report exact algebraic coincidences, relative squared errors
and raw and resolution-aware interval coverage. Predict that
both subtraction rules put every 103 within .03 and reduce
its mean squared error. Predict reversal increases mean squared
error. Report the same diagnostics at the other weights.
If the two rules coincide, count a single correction.

Also report the retrospective effect of using the existing
three-extra-pair fit for both 59 and 61 instead of (6,8).
This uses 38 pairs instead of 32. The 61 miss on state 25
in the original experiment remains a miss.

carrier: catalytic_tape
geometry: minimum worst error from one additional scalar response
tape-native loop: borrow, restore, infer the weights and test withheld readings
repro: python3 -B feedback208.py --check
hardware dependency: none
