# Two ways to build a question

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B wave16_replay.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, compare independently constructed generators on shared worlds
BRANCH_STATUS: OPEN
OFF_MOONSHOT: equivariant binary probes, fixed sensor, two inversions

At [Neon's Wave 16](../../neon_compass_aids/knowability_bridge/compass_invariant_to_generator.py)
revision 359fa6580 the generator builds proposals from active support
sets, set operations and coordinate flips. Reader 27 constructs the
question one coordinate at a time with a learned bound. On the same
fresh two-law panel, the two methods perform closely.

| Panel | Method | Guarantees | Answers | Follow-ups |
| --- | --- | ---: | ---: | ---: |
| 25 | Wave 16 | 193 | 312 | 1,510 |
| 25 | Reader 25 | 166 | 279 | 1,508 |
| 27 | Wave 16 | 203 | 319 | 1,518 |
| 27 | Reader 27 | 204 | 318 | 1,523 |

Each row has 480 devices and four available follow-ups. Each Wave 16
forecast was checked on all branches and against its raw paid path.
Wave 16 counted 87,068 complete candidate evaluations on panel 27.
Reader 27 scored 71,157 partials and 8,425 completions. These counters
exclude work inside the operations and are not elapsed time.

On [panel 26](score26.holo) the unmodified Wave 16 proposals scored
278/384 against 254 for reader 27, with 167 versus 161 on the newer
two laws. The former consumed 642 extra readings and counted 28,045
complete proposals. The latter used 690 and 3,017. **Only the
proposals** transfer in that stress test. Wave 16 treats every nonzero
sensor index as overlap. A separate four-law update and answer guard
are essential. All claims were correct and bills restored on all
three panels. The panels are historical comparisons, excluded from fit.
[Receipt](wave16.holo).

carrier: catalytic_tape
geometry: the partition of all possibilities after each paid observation
tape-native loop: borrow dirty bytes, disturb with each paid answer, read, undo and verify SHA-256 restoration
repro: python -B wave16_replay.py check
hardware dependency: none
