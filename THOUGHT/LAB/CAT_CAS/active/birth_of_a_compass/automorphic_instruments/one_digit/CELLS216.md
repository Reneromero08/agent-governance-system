# What can the eleven rounded readings rule out?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh cells216.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

The [wide stress box](FACE216.md) has both a failing center
and a passing corner. It ignores a fact the reader already
knows. Each of the first eleven weights must round to its
recorded millionth. I have seen the two verdicts. I have not
counted how many readings change at the passing corner or
examined any restricted-box verdict.

Hold the error model for 37 through 163 fixed at the
reference ranges padded by half a millionth. Keep the same
$10^{-7}$ target allowance as one arm. Use both original
unexpanded target meshes as a separate arm. Intersect the
first $k$ coefficient intervals with their true recorded
rounding cells, in prime order, for $k=0,\dots,11$. Count
how many original rounded observations change in each
stress witness. Apply the [same face reduction](EulerFace.lean)
to the limiting site, and test all ten cutoffs and seven
sites at every proposed point.

* For exclusion close every upper cell edge, which enlarges
  the allowed set. For a passing or failing witness move a
  point on an excluded edge inward by at most $10^{-18}$
  and recheck the actual rounding exactly. Earlier products
  stay excluded by the original padded test. Fixed targets
  must pass simultaneously on both meshes with one weight
  vector. For the padded arm use the minimizing target at
  50 and the other six target centers.
* I expect the unrestricted passing corner to change at
  least one observed reading. I predict that all eleven
  restrictions together will exclude every product at the
  two fixed meshes. I leave the padded-target result open.
  Record the first exclusion if there is one, and test
  each one-coordinate restriction separately before making
  a claim about the number of observations needed.

These constraints describe a numerical uncertainty set.
No witness here is claimed to be an automorphic state. This
is retrospective and uses the comparison ranges to construct
a conditional experiment. It is not a blind rule.

carrier: catalytic_tape
geometry: conditioning a stress interval on the actual observation
tape-native loop: borrow, restore, infer the weights and test withheld readings
repro: bash ../compass_cpu.sh cells216.py --check
hardware dependency: none
