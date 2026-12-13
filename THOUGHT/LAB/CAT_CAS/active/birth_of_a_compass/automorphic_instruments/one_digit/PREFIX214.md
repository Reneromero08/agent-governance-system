# Can the earlier weights explain the apparent reversal at 163?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh prefix214.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

The [single-weight intervention](t214_last.json) lost one
success per band. Packet 33 on 214–216 is special. Its fitted
product passes only at 163. With earlier weights frozen, every
.03 correction there fails. I have seen the old 212–214
[intervals](t212_bracket.json), including packet 32 passing
with the reference coefficients at 157 and failing at 163.
This follow-up uses only the **214–216** panel for new tests.

Replace all the fitted coefficients with the interval spanned
by their independent comparison values. Use both 47-term
coefficient lists through 47 and the modular solve and both
Fourier projections above 47. For the first eleven use the
unrounded values in those lists, not the rounded measurements.
Keep the same seven gas sites and all ten cutoffs.
Apply [the original integer enclosure](gas_boxes208.py) to
each mesh separately. A single exclusion rules out a joint
success. A pass must cover all fourteen comparisons.

* Test the reference intervals alone. Repeat with only 163
  widened by .03 in each direction, then also include every
  fitted weight through 157 in the preceding coordinate intervals.
* As a distinct stress test apply the original 212 padding of
  half a millionth to every reference coefficient and a tenth of
  a millionth to every component of the hull of the two meshes.
* I expect the first case to exclude all ten cutoffs on packet
  33, and widening 163 alone to retain that exclusion. I have
  no prediction on the other two or on how often corrected
  values rescue other packets. Keep open intervals explicit.
  Report every loss and rescue at the level of the whole menu.
  Preserve the original abstention. Check the final inequalities
  with Lean and FormalGen.
* All comparisons refer to independent numerical estimates of
  this model. The true weights need not lie in their hulls. The
  test cannot rule out other products, more factors or a change
  of objective. This uses the answers and earns no blind credit.

carrier: catalytic_tape
geometry: nested intervals of earlier coefficients and comparator readings
tape-native loop: borrow, restore, infer the weights and test withheld readings
repro: bash ../compass_cpu.sh prefix214.py --check
hardware dependency: none
