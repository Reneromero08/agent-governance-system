# When is the next block too expensive even for perfect information?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_landing.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 synthesize a phase test and Q34 transfer a sensor choice to a static observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: paid readings after hidden landings on finite periodic clocks

Additional analysis specified after seeing [scores](scores.json).
At 2,048 calibration pairs the all-delay estimator reached the full
single-probe payoff on all 352 paths. It spent an average of about
596 pairs at delay zero, where the reply law is constant across
clocks. At the primary 512 budget the mean fully charged result over
100 deployments was slightly negative. This suggests an economic
stopping test.

Use a **new panel** for the main follow-up. Keep all settings,
actions, selection, block size and timing fixed. Repeat eight panels
of 44 traversals, using panel IDs 8 through 15 in the registered
streams. Compare fixed training lengths 512 and 2,048 to stopping
with a cap of 2,048, separately for 100 and 1,000 deployments. Also
report a single deployment and the original eight panels as controls.
Use the same continuation on paired paths. No paid answer after the
stop may enter a stopped policy.

At each boundary including zero, compute from the exact likelihoods
the probability of each undirected graph. Consider committing to the
single-probe policy optimal for the most likely graph, first public
index on ties. Integrate its deployment value over every graph under
the posterior. If the expected regret of that plan over the entire
deployment horizon is no greater than the **next 16-pair fee**, stop.
No later strategy paying for a block can exceed the known-graph
ceiling before fees. At a certified stop use the proposed policy.
When the limit is reached without a certificate, retain the original
truncated-posterior policy. Include abstaining before the warm
readings as an alternative with value zero, both in the stopping
test and in the final choice for this stopped controller. At the
limit evaluate the quantized policy under the exact posterior for
this comparison. Report how often each decision occurs.

Report the training length, the frequency of stopping by certificate,
and the realized net including warm, optional and training readings.
Compare conditional values on the same test distribution as before.
This is a sufficient stopping rule. A failure to certify does not
establish that another block is worthwhile. The bound presumes a
correct shared model, a full block as the smallest paid action,
and no subsequent updates from deployment tickets. Keep all adverse
results. No fee or budget is chosen on the new panels.

## Next step

carrier: catalytic_tape
geometry: two named rings and a family of directed one-step traversals
tape-native loop: borrow, shift by pi, extract paid sensor bits, reverse and verify
repro: python3 -B run_landing.py check
hardware dependency: none
