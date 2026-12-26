# Could an independent choice of training length do as well?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_landing.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 synthesize a phase test and Q34 transfer a sensor choice to a static observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: paid readings after hidden landings on finite periodic clocks

Exploratory comparison after reading [the follow-up](stopping.json).
At horizon 100 the stopping rule gave a positive fully priced mean on
the eight new panels. The original comparisons also changed mean cost
and the final decoder. To separate the effect of **when** the learner
stops, hold the decoder and selection rule fixed.

Replay every block of the eight new panels from their public sensor
paths. At every boundary below 2,048 pairs apply the same conditional
decision that would be used at a certified stop. Deploy the policy
for the leading graph or abstain before the eleven readings. At
the final boundary use that horizon's original cap rule, even when
the replayed path would have stopped earlier. Keep the original
registered fixed policies separate.

For each horizon, break the association of the stopping time with
the replies. Cross each path with every stopping time observed on
these panels, with multiplicity. This gives the same histogram and
exactly the same mean fee. Check also the cross restricted to paths
on the same directed clock. Allow the reader in these comparisons
to see every genuine answer up to the assigned length. Compare also
with the single best fixed block boundary on this same sample,
including not entering at all. Reuse the eight panels. No independent
generalization claim is attached to these controls.

The [ghost reply control](../active_cadence/ghost_reply.py) motivates
holding the policy and cost distribution fixed. Here the object being
reassigned is a time, rather than an individual reply.

## Next step

carrier: catalytic_tape
geometry: two named rings and a family of directed one-step traversals
tape-native loop: borrow, shift by pi, extract paid sensor bits, reverse and verify
repro: python3 -B run_landing.py check
hardware dependency: none
