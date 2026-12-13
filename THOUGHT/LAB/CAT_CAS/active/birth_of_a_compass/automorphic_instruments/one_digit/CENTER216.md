# Will a better center actually pass the local tests?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh center216.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

The [retrospective interval test](CURVE216.md) put the
proposed center within .01 on all 11 first eligible triples.
Its incumbent did so four times. Both the vertex and interval
midpoint hit. This follow-up asks about the actual solver.
The two earlier one-call rescues used the **end** of each
path. This diagnostic uses the **first** eligible point.

1. On every path, take the first eligible triple. Replay the
   incumbent next fit. Compare one call at the vertex with
   one at the clipped interval midpoint. Keep the original
   ceiling, search width, numerical rank, Hecke and endpoint
   conditions for that band. Compare accepted estimates
   against both numerical spectral parameters, requiring
   absolute errors strictly below .001. Record false accepts,
   every failed alarm and all costs. I predict at least
   ten accurate acceptances each for the midpoint and vertex,
   and at most four for the incumbent.
2. Separately remove only the eight-step extrapolation cap.
   Retain the direction, positive curvature, decreasing loss,
   displacement and in-domain conditions. Evaluate every
   newly admitted triple against both spectral parameters.
   Compute the same $D/40$ interval. I predict some intervals
   wider than two steps and at least one reference outside
   a proposed interval. Test the first newly admitted triple
   on each path with the same three local calls. Preserve any
   wrong acceptances. This is a stress test of a guard, with
   no replacement of any recorded forecast or interval.

Every trial reuses an earlier packet. These accuracy counts
are conditional on selection and overlapping paths. There is
no wave or product credit for a successful local fit here.

carrier: catalytic_tape
geometry: separating local support from the cost of reaching it
tape-native loop: borrow, restore, infer the weights and test withheld readings
repro: bash ../compass_cpu.sh center216.py --check
hardware dependency: none
