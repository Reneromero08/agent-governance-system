# What changes when we keep local search and remove the phase update?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B native_pair.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, isolate which step in a supplied repair actually contributes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite planted formula controls on a pinned solver, no general complexity inference

The new [native solver](../../../c_wall_4_weak_eth/kikuchi_torus_avx2.c)
and [generator](../../../c_wall_4_weak_eth/race_avx2_vs_kissat.py)
at 41b4c8a7 address the start sensitivity in our [earlier test](REPORT.md).
The change replaces the numerical method and adds a larger search over
spectral candidates. I reran the new version and varied one component.
This test does not repeat the complete 34-instance solver race.

The native benchmark's k2_only arm drops both the phase update
and local search and uses one cycle. To measure the contribution
of the phase update alone, use the coupled mode for both arms.
Allow four restart cycles, the same candidate construction and
5,000 local flips per refinement. Vary only `--torus-steps` between
0 and 40, alternating the order. Early success can change how many
candidates an arm needs. The ablation retains spectral initialization
and cubic orientation. It removes the iterative update only.

| Panel | Zero steps | Forty steps | Lanczos iterations summed, zero / forty |
| --- | ---: | ---: | ---: |
| Formula seed 9840 and solver seeds 10000 to 10023 | 24/24 | 24/24 | 1,032 / 1,004 |
| Formula seeds 641201 to 641208, solver seed 1337 | 8/8 | 8/8 | 316 / 288 |

The first panel is a single instance with many starts. The second
contains eight more formulas at the same size, 500 variables and
2,907 clauses. Both panels use the planted distribution with p0 = 0.24.
On five of the 24 starts the 40-step arm reached a solution before
local flips on its winning candidate. The zero-step arm never did.
On the eight additional cases both arms needed local search. The
two arms returned identical assignments on only 7/24 and 3/8 cases.

**The new 24/24 result reproduced.** The update changed the solution
path but contributed no additional solves on these panels. It may
change cost or matter on harder instances. The original timing and
other solvers were outside this comparison.

The [checker](native_pair.py) parsed every clause of each input file
again and scored all returned binary witnesses independently. The
solver reported restoration in all 64 executions. A separate build
and repeat reproduced [all stored assignments](native_pair.json)
and iteration counts byte for byte. Timing is excluded from the
deterministic records. Both passes used the Lab Python, gcc and
managed disk-backed Scratch. Set TMPDIR to the managed payload and
run `python -B native_pair.py check`. This test pins the two source
files. Native compiler and processor differences may affect numerical
paths on other machines.

carrier: catalytic_tape
geometry: the same starting vector and candidate family with the iterative phase update enabled or disabled
tape-native loop: check the native solver's reported SHA-256 restore and independently verify returned assignments
repro: python -B native_pair.py check
hardware dependency: none
