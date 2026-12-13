# Exploratory test of an extra unknown

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B third.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 separate two hidden weights with a choice of reflection sites
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates missing Hecke coefficients and identifies individual states

After seeing [the registered results](results.json), we looked at
the error of the 17-equation least-squares fit on the 469 published
states. [Projecting the true contribution at 47](diagnosis.json)
through that same fit explained most of its error at 43. This
diagnostic used the answer. It prompted a different calculation.

**Can we solve for all three weights using the same data?** Add
the 47 column, including its 94 multiple, to the 17-equation matrix
and take ordinary unweighted least squares. The inputs available to
[the solver](third.py) are the fitted radius, the weight at 2, and
the saved 17 equations synthesized from twelve prime weights. Freeze
[all three predictions](third.json) with SHA-256
`74238b1e19f93eaf7c2654a0fc13782ba3829080327660e17ef6d4061d8ced58`.

Report the **raw** error of each weight and count states with all
three within .01. For the 54 generated forms our discovery files
stop at coefficient 45. At the already recorded radii, repeat the
two original collocation solves and retain the 47th coefficient.
Check the first 45 against the archived values, and flag any
discrepancy at 47 above 1e-5 between grids. Use the second grid for
the score. Report flagged cases without silently removing them.

This is an exploratory reconstruction on previously analyzed states.
None of the 523 are a new validation panel for this extension. Keep
the original identity matches and fourth-zero forecasts unchanged.

carrier: catalytic_tape
geometry: two reflection sites with different responses to the next prime
tape-native loop: borrow, restore, fit on twelve weights, match three zeros, verify the fourth
repro: python3 -B score.py --check
hardware dependency: none
