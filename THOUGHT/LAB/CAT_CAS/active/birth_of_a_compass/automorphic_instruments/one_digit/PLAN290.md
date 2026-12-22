# Study 290. Add a separately calibrated spatial instrument

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify290.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test common labels with an independently calibrated spatial reader
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: seed-only numerical cosine waves and synthetic digitization

Research-Gate: diagnostic replication against a frozen support graph, no policy optimization

## Freeze before computing any new masks

Use the two original catalogues and every case from [289](STUDY289.md). Pin cross289.json at 5163a019f4838e270fe2fe4110aec0577c8e151a69ac50a3c556c4f32349fe23 and audit289.json at 9efeb941d7a66da832ee47b1f6d6b1b851bd0802b5f89bd824d3436872d544b8. The 20 and 45 rows with global_label true in the two audit distinction lists are the complete test set. Keep the old public context, components and all possible masks unchanged. Prediction under test: all 65 pairs stay in distinct components after adding the new reader without revealing its name. One merger refutes full invariance. No additional bands, thresholds, selection among readers, training or subsequent tuning. The Study 288 policy stop stands.

## Independent numerical calibration

Only the 76 original seed records and their archived refined spectral locations from scan239 and levels240–242 supply wave data to the reader. No earlier coefficients, component labels, accuracy widths, padding, old masks or test outcomes. Fit unit-normalized even cosine modes by projection on a folded midpoint grid, radius 24, quadrant order 44, heights h = r/(36π), 1.11h and 0.63. Numerical control at radius 26, order 51, heights 0.97h, 1.07h and 0.66. No spectral search.

For each of the fifteen required modes sample the folded field on a separate order-32 quadrant grid at its turning height r/(2π|m|). Inject a unit cosine orbit into the unfolded sensor to calibrate response, and check other modes and normalization. A synthetic absolute uniform digitizer rounds each scaled field sample to the nearest multiple of 2^−12, without saturation. Use the half-step times the exact projection weight L1 sum divided by the measured gain plus a fixed 1e−7 numerical guard per coefficient. This choice defines one instrument. It is independent of how many distinctions pass. Check the guard on all levels by comparing each unrounded spatial extraction and both numerical solves. If violated, record failure of calibration rather than widening the guard. Check every reconstructed interval against its unrounded input and validation fit, pure partners against all six zero tests, and a zero-input control. Use one CPU thread and seal the numerical readings before opening the old report. This is a finite synthetic instrument with a checked numerical discrepancy, not independent physical observations or certified infinite-wave enclosures.

## Grading and cost

Mix coefficient intervals 99:1 after acquisition. Evaluate all six covariance intervals using the prime-square correction and zero-aware squaring. Preserve the six-bit decisiveness mask. Count separately (1) different replies on the new reader, (2) disjoint pooled supports, (3) separate components after transitive closure with all other candidates. Also check whether the original decoder can be extended without merging any old labels within each context, if the instrument identity is known versus hidden. For every failed pair supply a shortest chain of actual overlapping masks. Controls: reinsert existing reports with zero loss, add a common constant mask to force all within-context mergers, check graph results independently. All 362 held mixtures, all 65 obligations, 76 levels, one new instrument and one validation solve per level. No scoring on selected examples alone. Store results for Compass reuse.

Carrier: catalytic_tape
Geometry: component mergers under a new observation channel
Tape-native loop: lend a channel to the support graph, extract merger witnesses and check restoration
Repro: bash ../compass_cpu.sh verify290.py --check
Hardware dependency: none
