# Scientific Compass protocol

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q6, Q31, Q32 and Q34 under changing evidence requirements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed probes outside Wall 2

Design fixed before the new train and test draws. Menu 47, the 190 old
balanced questions and the six-port reversal motivated this design. They
are retrospective checks, excluded from the fresh scores. This is an
internal calibration with fixed seeds, without a sealed external holdout.

## Decision

In a world of n signed ports, the hidden translation m is uniform on
signed permutations. The receiver has input x. The question is whether
two named signs of m x agree. A public probe a returns the receiver's
implementation inverse(m) a m. Each plan costs two full calibrated
probes. Commit to AB or AC before any receiver response. The anchor A
is compulsory. The requirement is known before the choice.

After purchase each compatible translation gets one vote. Let p be the
fraction voting yes and c = max(p, 1-p). An answer is allowed when
c >= t, including equality. Otherwise abstain. A qualifying answer takes
the majority. Score coverage Pr(c >= t), correct mass E[c 1(c >= t)],
and accuracy among answers. Coverage measures availability under the
required reliability. It is not a reward for an unqualified guess.

Compare t = 2/3 (usable evidence) with t = 1 (discovery). Give these
contexts equal weight on the same menus. Also test 3/4 and 4/5 as
intermediate requirements. Never round a confidence for thresholding.
Split ties evenly. The primary estimand is the paired coverage gain
of a context-aware observer over the best context-blind choice per menu
even if that choice has access to the full prior. Also compare with both
trained specialists, uniform random and a context-aware exact planner.
Report the subset where the two primary optima strictly conflict,
including its denominator, regardless of its size.

## Observers

Fit two independent training streams. Each purchase supplies one observed
confidence to a table, training both alternatives on a feedback panel.
Keys describe possible rewritings of the query under public symmetries.
Use a conflicting-sign flag, signed image count and number of ports used.
Pool the conflicting case, then back off from exact keys to image count
and then the global histogram. Record fallback. The fixed reliability
and discovery observers always maximize the empirical probability for
their assigned requirement. The adaptive observer learns the distribution
once and changes its choice with t. No retraining and no test outcomes
in the ranking. Report agreement across independent streams and under
a signed recoding and a swap of the optional buttons. Include a wrong
requirement control and a learned table with training feedback shuffled.

Compare the original Compass R, E alone, E / grad_S, question information,
response coupling, excess joint information, and expected disagreement
between two independent compatible translations. The latter is a
J-inspired alternative check. Response coupling I(reply B; reply A)
or I(reply C; reply A) is an analogy to the Q32 proxy. Neither recreates
the original semantic experiment. Excess joint information subtracts
the two individual question informations from joint question information.
It can be negative. None of these scores computes IIT Phi.

Use the original Compass definitions with E = mean absolute vote bias,
grad_S = population standard deviation of that magnitude floored at
1/(2^n n!), sigma = 0.27, and Df the participation ratio of the matrix
of conditional pair means. Keep these definitions even if R loses.
Compare across the full menu distribution and the strict conflicts.

## Worlds and accounting

- The pilot has A=(12)(34)(56), B=(24), C=(16)(23)(45), ports 1 and 4,
  x all positive. Exhaust all 46,080 translations independently.
- Train each observer on 192 six-port and 192 eight-port matching menus,
  with independent streams 31501 and 31502. Use seed 31505 for shuffling.
  Exclude the pilot geometry up to relabeling and exchange of options.
- Test on 384 fresh ten-port matching menus, seed 31503. Separately use
  128 ten-port unrestricted menus, seed 31504. The size split excludes
  all training menus up to relabeling. Do not discard easy or tied menus.
- Matchings use a random perfect matching A. Independently choose one
  through n/2 disjoint swaps uniformly in number for each optional button.
  Forbid direct matching of the queried pair on any button. Require
  distinct unsigned buttons. Half the menus use ordinary swaps, half
  independently signed wires, then randomly reorient the common frame.
  Unrestricted menus use three distinct uniform signed permutations.
- Sample one m and one x per menu for a reversible tape audit and realized
  scores. Decode each returned operation through n single-minus inputs
  and n ports at four dirty phases, invert and verify. Acquire A,B,C for
  common evaluation. No policy may use more than A and its chosen partner.
  Record evaluation cost separately from the two-probe decision budget.
- For primary comparisons average over the entire uniform prior by
  enumerating sign states and possible query rewrites. Check unanimity
  against the rank predictor, and check the estimator against direct
  frame partitions on small controls. Bootstrap 2,000 resamples of whole
  menus for paired differences at the two main thresholds averaged
  together, seeds 31511 and 31512. These intervals condition on training.

## Next step

carrier: catalytic_tape
geometry: signed coordinate changes, response partitions and competing votes
tape-native loop: borrow, disturb, sense both probes, invert, verify complete bytes
repro: python3 -B run.py --check
hardware dependency: none
