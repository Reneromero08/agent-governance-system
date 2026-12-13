# Can a symmetric policy improve every population?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_frequency.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 price frequency evidence for a single complete measurement
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite histories on a three-action cube

Separate exploratory follow-up after [the uniform optimum](frequency.json)
and the Lab board's TIME-01 observation. The latter reports gains at
fixed memory, so the gap to the reset policy alone cannot price memory.
The uniform optimum lost against reset on populations 28, 35, 39, 40
and 41. The latter four need an upgrade. Can a change of objective
protect *every* population at the same cost? Keep the same 70 worlds,
time, observations, certification, always-buy tie rule and uniform
evaluation. Freeze the original record at
`65bc66cab0b7f30a6fe050ef9a55737ea30cacc9577a690e3e2410766e16cb91`.

## Search

Use action-permutation invariant integer weights at least one unit
per population. Vary them after seeing deficits. First give twice
the regular weight to 28 and 41, and 1.2 times to 35, 39 and 40.
Do not supply the actual population to the controller. Re-evaluate
the chosen policy in the original game by forward counting. Report
any remaining losses and the headroom under the uniform optimum.
Seek a single deterministic policy. A mixture must be marked separately.

For a sharper bound, if an integer weight is b plus a nonnegative
bonus, subtract each bonus times that population's reset score from
the best weighted total and divide by b. This is an upper bound on
the total of any rule with every population at least at reset.
Assess the gap with integer arithmetic. This is a search within the
finite evaluation model. No held-out population or generalization
claim is intended.

## Next step

carrier: catalytic_tape
geometry: surviving worlds, frequency and per-population constraints
tape-native loop: borrow, extract and restore the event table, optimize, replay with uniform scoring
repro: python3 -B run_frequency.py check
hardware dependency: none
