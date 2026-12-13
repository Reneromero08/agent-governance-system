# How far does the wider fit reach?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh reach212.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

The [61-pair fit](t212_reflection.json) and [placement controls](t212_placements.json)
already contain point estimates through prime 151. After grading
through 107 the two wider designs agree to within .001 at 109
and 113 but disagree by over 1 at 127. The 131 estimates appear
strongly damped. Test these four previously ungraded weights on
all 35 states with no changes to the fits. Their status in the
fit is important. The model applies a unit penalty to every
prime beyond 107.

I predict that both wider designs pass .001 on every state at
109 and 113. I expect the two short-range designs to miss at
least one state at each of those primes at .03. I predict the
wider designs will each miss at least one state at .03 at
both 127 and 131. This tests a limit of these fitted rules,
not an information limit. Report maxima, signs and counts
at .001, .03 and .10, including misses.

The last wide turning mode $53\exp(.75)$ is close to 112.
The next two primes 127 and 131 test how reliable extrapolation
is. I am using the turning point as a design heuristic. No
discontinuity at 112 is implied.

Use one independent 184-term modular solve and two Fourier
projections of the original 47-term references with different
grids. Apply the previous rank, residual, through-47 and
$10^{-6}$ reference spread checks. Include any fault as a
failure and report it separately. Relative to the new fit
these are unseen target coefficients of the same states.
They are not independent new states or physical data.

carrier: catalytic_tape
geometry: four withheld primes beyond the original weight panel
tape-native loop: borrow, restore, infer the weights and test withheld readings
repro: bash ../compass_cpu.sh reach212.py --check
hardware dependency: none
