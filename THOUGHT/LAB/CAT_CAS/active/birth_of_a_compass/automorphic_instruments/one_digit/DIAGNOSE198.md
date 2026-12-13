# Can the observer predict the cost of ignoring a prime?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B diagnose198.py score --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

Supplement to [the primary test](TRANSFER198.md), recorded while
building the panel, before forecasting on it. An implementation
check on one packet of the earlier 196–198 panel showed that
projecting out 37 can move the fitted parameter by about .000017.
All primary outcomes stand separately.

For eleven measured weights let $a=Sz/\|z\|$, $b=Sv/\|z\|$ in
the primary notation. Use the local project fit on the ordinary
global search. At its fitted parameter $\hat r$ and inferred weight
$\hat w$, approximate $J=a'(\hat r)$ by a centered difference of
step $10^{-5}$. Predict the signed error of the **plain** parameter
relative to the second collocation grid by

$$d=\hat w\frac{J\cdot b}{J\cdot J}.$$

This is the omitted term in a linear least-squares fit. It ignores
the projected residual and curvature. Keep all cases including
global errors, degenerate directions and bound hits. If the
denominator vanishes use zero and mark the event. Predict at
least ten forecasts with $|d|\ge10^{-5}$ and the correct sign
on at least 90% of these. Predict that subtracting $d$ reduces
the median absolute parameter error at least fivefold.

For a second diagnostic label a packet at risk when the maximum
relative difference of plain gas ratios from project gas ratios
is at least $10^{-5}$. Predict at least one true warning and at
most two erroneous decisions in total across all states. Report
the whole confusion matrix against the seven-ratio test. These
diagnostics see neither independent waves nor direct references.
They cannot change a forecast or rescue a failed state.

carrier: catalytic_tape
geometry: forecast bias from the projection of an unseen mode onto a parameter derivative
tape-native loop: borrow, restore, predict weights, pair triples, test the fourth
repro: python3 -B diagnose198.py score --check
hardware dependency: none
