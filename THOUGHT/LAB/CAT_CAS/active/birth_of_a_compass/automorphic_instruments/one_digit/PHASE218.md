# Why did the scalar search miss three matrix candidates?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh band218.py panel --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

The [original test](TRANSFER218.md) returned 35 paired
matrix states and 32 scalar admissions from 33 minima. No
scalar candidate was missing from the paired set. I have
seen those counts, the first sweep alarms and the algorithms.
I have not inspected which states were missed or their
locations, spacings, coefficients, local losses or reference
waves. This is a **separate diagnostic**. Keep every original
admission. Wait for the commitment of all reader predictions
before running it. The command above reproduces the original
sampling rule.

1. Use the same two physical grids, scalar residual and all
   original tests. The original spacing is $s=1/400$. Sample
   the original mesh and also meshes offset by $s/4,s/2,3s/4$.
   Retain the same exterior padding in mesh indices. Each phase
   uses its own local minima and the original refinement
   radius $s$ on both grids. Require the zero-offset result
   to reproduce the recorded scalar search. Record the counts
   by phase, the union of their hits and every loss.
2. Interleave those exact samples into one fine mesh. Compare
   the fine local minima using radius $s$ and radius $s/4$
   on both grids. Keep the original rank, refinement, residual,
   Hecke, domain, duplicate and cross-grid checks. Record every
   rejection and comparison flag. Share samples but charge
   every scalar fit and full refinement in each arm.
3. After making proposals, compare them to the frozen paired
   matrix set, with no transfer of spectral parameters. For
   each missed state measure its nearest neighbor separation,
   the distance to the nearest coarse sample and local minimum,
   and the number of local search windows containing it.
   Report the closest refined position even when rejected.
   Distinguish lack of a local minimum in range from failure
   after a candidate was proposed.

I predict at least one original miss will be recovered by
a pure change of sampling phase. I expect the union of the
four phases to improve on any one phase, and the finer mesh
with the smaller radius to recover all 35 states. I expect
at least one original miss to have no minimum in range.
If an arm loses a previously recovered state, report it
even if its total count is higher. Shared interpolation,
operator and coefficient assumptions remain, so this
comparison cannot establish spectral completeness.

carrier: catalytic_tape
geometry: sampling phase, grid spacing and search width on a fixed scalar residual
tape-native loop: borrow, restore, infer the weights and test withheld readings
repro: bash ../compass_cpu.sh band218.py panel --check
hardware dependency: none
