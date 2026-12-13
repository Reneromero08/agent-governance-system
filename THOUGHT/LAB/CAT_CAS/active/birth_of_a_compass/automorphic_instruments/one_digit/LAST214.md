# Can a product require an inaccurate last weight?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh replace214.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

## After the original grade

On 214–216, every one of the 12 successes through 163
had an error above .03 at 163. This observation alone does
not say whether the error mattered. The large majority of
estimated 163 weights were inaccurate. The [existing
grade](t214_results.json) stands.

Keep all fitted values through 157 frozen and intervene only
at 163. Use the same ten-ppm test on all seven ratios and
both direct numerical meshes. Repeat retrospectively on
the existing 212–214 comparison with the same 1.08 placement
and 224 modes. Both panels have already been scored for other
questions. I have not yet evaluated these replacements.

1. Check the fitted point, then substitute each of the three
   reference values separately. Distinguish a success that
   depends on the error, one that survives, and a miss that
   becomes a success. My expectation is that most of the
   12 remain successful. I expect at least one change in
   either direction across both panels, with no promised sign.
2. Test the entire interval from the smallest comparison minus
   .03 to the largest plus .03. This is deliberately broader
   than the intersection of the three .03 tests. Use the
   [outward integer enclosure](gas_boxes208.py) throughout.
   Bisect open intervals to depth 14 at most. A pass must hold
   for every site on both meshes. A failure requires at least
   one exclusion for every subinterval. Preserve mixed outcomes
   and open boundaries. No claim about the true coefficient
   outside the comparison model.
3. An inaccurate success is robust evidence of compensation
   only if the whole interval is excluded. A failed point
   repaired by all three replacements may still have an
   unresolved interval. Report both directions even if neither
   shows up. Keep original packet 24 separate. Check the
   integer inequalities on the final intervals with FormalGen
   and Lean. This experiment can use the answers. It does not
   earn any predictive credit.

carrier: catalytic_tape
geometry: a controlled intervention on the last factor of a finite product
tape-native loop: borrow, restore, infer the weights and test withheld readings
repro: bash ../compass_cpu.sh replace214.py --check
hardware dependency: none
