# Is the wider box truly ambiguous?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh face216.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

The [interval search](GAP216.md) left only one decision
open on packet 32. This is a separate stress condition,
using the reference range of every prime coefficient plus
half a millionth each way. For each target coordinate use
the range of both meshes plus a tenth of a millionth each
way. A simultaneous choice in these boxes need not be a
physical state. The 163 cutoff remains open, with site
$t=50$ limiting its lower bound.

For a normalized product $A/B$ and target $T$, acceptance
requires $G=10^{10}|A-BT|^2-|BT|^2<0$. When a single real
coordinate varies, both $A$ and $BT$ are affine. Test the
sign of the divided difference of $G$ over the full current
box at 50. For each sign-definite coordinate, move to the
endpoint minimizing $G$. Repeat on the resulting face.
A nonnegative lower bound there excludes the original box.
If progress stops while the bound is inconclusive, report it.

Also seek an explicit pass. Take those minimizing endpoints
and the centers of any remaining intervals. Test the actual
rational choices against all seven sites by outward rounding.
First keep the other six targets at the middle of their
ranges. Then try the nearest allowed target coordinate to
the product at each site. Test the center of every interval
as a separate control. Require any witness to lie inside
the exact rational input intervals, prior to rounding.
Lean will check the scalar difference identity and the
supplied bound comparisons. Python constructs intervals and
selects endpoints.

I predict an allowed passing point and an allowed failing
point in the stress box. If every point fails, retain that
as stronger evidence. No classification changes the .03 test
or the frozen comparison to each actual mesh.

carrier: catalytic_tape
geometry: exact one-coordinate differences on an uncertain Euler product
tape-native loop: borrow, restore, infer the weights and test withheld readings
repro: bash ../compass_cpu.sh face216.py --check
hardware dependency: none
