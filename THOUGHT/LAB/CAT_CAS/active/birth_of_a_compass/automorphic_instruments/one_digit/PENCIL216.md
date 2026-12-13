# Can a second detector test an unmatched first-grid discovery?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh pencil216.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

## Supplemental protocol after seeing the counts

The [frozen test](TRANSFER216.md) requires coverage of the
scalar search by the paired matrix catalogue. The first matrix
found 34 candidates and the second 33. They agreed on 33.
The scalar route accepted 34, adding one to the union. There were
no comparison flags. The coverage criterion failed. I have seen
the counts and search alarms. I have not examined the location,
weights, projected roots near the discrepancy, comparison wave
or final scores to select this follow-up.

Keep the original catalogue and all 34 admissions unchanged.
Do not run this test before committing the reader decisions.
The diagnostic receives no input from the policy and changes
none of its measurements. The two grids and scalar search share
model assumptions. This test cannot prove spectral completeness.

### Competing explanations

The projection can miss a proposal, a numerical local refinement
can reject it, or the second grid can fail to admit the candidate
even at the first grid's estimate. Test the following in order.

1. For **every** unpaired first-grid candidate, send its estimated
   spectral parameter alone to the second grid. Use the existing
   bounded refinement window of .000075 on either side, then
   the original full refinement and residual, Hecke, spectral,
   uniqueness and pairing thresholds. Reject an ambiguous
   pairing. Charge every extra refinement. Do not locate the
   missing candidate by consulting the scalar list.
2. Independently repeat the second matrix projection using
   seed 538183 at the original 800 cells. Also test 1,600
   equal cells with the original seed 538182. Keep the same
   real and imaginary filters in units of one cell, the same
   absolute local window and all full checks. Run both whole
   searches without supplying first-grid estimates. Record
   any new or lost candidates.
3. Compare the accepted sets with the first grid and the
   original scalar list only after proposing candidates. Trace
   the nearest original proposals, their actions and their
   distances relative to the refinement window. Retain
   disagreement and count every trial. A projected root near a
   candidate is insufficient evidence of a certified state.

I expect a proposal failure on the second grid and recovery
by sending the first grid's candidate. I predict at least one
of the two independent projection changes also restores
coverage. A different seed tests sensitivity to the projection.
Smaller cells test the local approximation. Neither test alone
can diagnose the exact origin of the error. This is a diagnostic
prediction following a failed coverage check. It has no credit
on that check.

carrier: catalytic_tape
geometry: transfer of a spectral candidate between two measurement grids
tape-native loop: borrow, restore, infer the weights and test withheld readings
repro: bash ../compass_cpu.sh pencil216.py --check
hardware dependency: none
