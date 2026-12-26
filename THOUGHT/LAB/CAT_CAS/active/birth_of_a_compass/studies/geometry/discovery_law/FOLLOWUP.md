# What returns together?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 experiment selection and Q34 transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed probes outside Wall 2

Exploratory design written after seeing the first failure on the two-step
questions, before running the following test. The first selector chose a
return measurement at one port. It falsely predicted zero in 64 shifted
trials. Its entire input series for that port is identical under both
questions. It cannot distinguish them with more training of that head.

## Second search

Reuse the one-step predictive model. Supply two new operations, packing
a pair of readings into a two-bit symbol and testing whether a Boolean
function of that symbol stays constant across a simulated history.
Allow all 16 Boolean functions equally. Rank by total absolute error on
the original training feedback. Keep all ties and deploy the lowest
truth-table ID. Enumerate initial sign vectors uniformly, with lags 0
through 32, using predicted dynamics only. Score the fraction of vectors
where the proposed reading remains constant. The uniform preparation
and stationarity criterion are researcher-supplied. No parity positions,
rank rule, commuting maps or test feedback enter this search.

Retest the two old panels separately. For a new transfer test draw eight
fresh pairs per odd size 5 through 15, seed 31407. Sample a separation
uniformly from 2 through n-2. Neither training size is odd. Score both
arms against the exact evaluator, including false zeros. Use a fresh
random preparation (seed 31408) to check the learned reading over the
first 2n presses, including lag zero, on the reversible sensor for both
arms of every fresh pair. Test all four-port single actions and questions,
including the identity. This last family includes nontransitive actions.

This is bounded composition. The researcher supplies both search spaces
and chooses when to start the second search. The test cannot demonstrate
spontaneous creation of new access or autonomous recursive development.

## Next step

carrier: catalytic_tape
geometry: two-port histories from the shared predictive representation
tape-native loop: borrow, disturb, measure the proposed word, invert, verify
repro: python3 -B run.py --check
hardware dependency: none
