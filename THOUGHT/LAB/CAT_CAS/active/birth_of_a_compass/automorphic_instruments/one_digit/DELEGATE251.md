# Study 251. Independent checks from the Compass swarm

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify251.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 seek falsifiers of a prime-weight experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical Picard calibration on the existing 76 levels
OFF-FRAME: estimate coefficients conditional on a common gain

The delegate skill ran four independent, text-only Complementary sessions
through OpenCode Go with DeepSeek v4.1 Flash. Each received a measurement
definition and a separate mathematical question. None had file access,
tools, helpers, sealed observations or reference answers. One OpenCode
server stalled before starting its model session. The retry used the
same receipt, rechecked the three completed results and ran the missing
instrument question. [Route and answer hashes](delegate251.json) record
the recovered batch. The local coordinator designed and ran the experiment.
The first design was frozen before the complete batch returned. These
reports serve as independent checks and suggestions.

| Question | What the proposal establishes | Local check or correction |
| --- | --- | --- |
| Frequencies | Conjugate rays give a sine factor. Collinear radial multiples share their angle. | The cubic power alone omits a mixed term. At norm 125 include both $\nu^3$ and $5\nu$. Check the subtraction in [OddMoments](OddMoments.lean). |
| Instrument | A ratio of norms can isolate the sum in a squared-magnitude spectrum with corrections. Norms 25 and 26 can interfere. | The log representation has a different expansion. Its ratio-25 coefficient is also needed. The selected angular channel is 64 in the follow-up. A weight of 2.6 from one example exceeds the working bounds. |
| Obstruction | Exchanging branches preserves every magnitude. A small disk can also hide the product if every other split pair is symmetric. | The cutoff argument requires that restricted background. The actual disk reaches 68. The solver uses the unit-normalized Hecke recurrence, so the proposed factor of five in one recurrence is inapplicable. |
| Audit | A common gain should disappear. For real coefficients the magnitude is even in time. | The generator groups real radial coefficients after factoring out a common imaginary unit. The negative times give complex conjugates up to phase. Tests shift the logs by a constant, check byte restoration and grade a cyclic misbinding control. |

For a concrete distinction, compare $\{1,0\}$ with $\{3/4,1/4\}$. Both
sum to one. Their sums of squares are $1$ and $5/8$. With a symmetric
background and a disk below norm 125, only degree one and degree two
odd differences at the chosen prime contribute. Dividing by $a-b$
leaves $1$ and $a+b$. The two unordered pairs then agree on every
available magnitude. This is a synthetic family of coefficients.
No existence of a paired Picard eigenfunction follows from it.

carrier: catalytic_tape
geometry: conjugation, frequency aliases and symmetric invariants
tape-native loop: replay predictions on restored packets and verify the interval decisions
repro: bash ../compass_cpu.sh verify251.py --check
hardware dependency: none
