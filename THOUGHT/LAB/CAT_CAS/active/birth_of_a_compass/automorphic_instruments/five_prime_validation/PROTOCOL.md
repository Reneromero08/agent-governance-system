# Register the five-prime transfer and fourth-root prediction

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B evaluate.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer of a five-prime fingerprint and external numerical zero comparison
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical comparison on a finite set of published odd Maass forms

The [previous panel](../hardening/README.md) found that five prime
weights sufficed for three-root identification at a .03 margin on
14 odd level-one states with 20 <= r < 30. Keep both the budget and
the margin fixed on every odd level-one record with 30 <= r < 40
in the same [LMFDB release](https://doi.org/10.5281/zenodo.15490636).
This is a new census of 22 states. Select by metadata only. The
prediction fixture contains exactly two records per state, the
published spectral seed for wave construction and the coefficients
at 2, 3, 5, 7 and 11 for arithmetic construction.

## Prediction and matching

Reuse the previous 24-term modular collocation wave generator, the
257-point wave sampling and the five-point odd reflection prime fit.
Set only the upper end of the fit search to 42, two units beyond the
band as in the previous panel. Keep the root window [.125,36]. Use
independent PCG64 streams spawned from 538032 for order and tape
acquisition. Wave samples carry the same random signed scale as
before. The arithmetic view receives five labeled weights and
no spectral parameter. The wave generator receives the spectral
seed and no coefficient table. Generate the first four sign-change
ordinates locally. For scoring, pass only the first three ordinates
to the strict matcher at the fixed .03 maximum coordinate difference.
A wave/prime pair identifies a state when it passes the margin and
is the only accepted pair in both its row and its column. Count
every accepted off-diagonal pair before the uniqueness rule.

Seal and commit predictions and the match matrix before generating
the reference. Forecast at least 19 of 22 correctly identified and
at most one wrong threshold pair among the 462 mismatched pairs.

## Fourth-root reference

Use PARI/GP 2.17.3's generic L-function machinery with conductor
1, weight 1, real self-dual coefficients, gamma shifts 1 +/- ir,
root number -1 and no poles. Use the first 256 tabulated coefficients
and the published r. Access these in a separate process that receives
no predictions, fit outputs or matching data. The common catalogue
supplies the rounded spectral seed and the five weights. The reference
uses a separate implementation and a much larger coefficient packet.

Search on [.001,36] with lfunzeros at 96 and 128 working bits and
mesh divisors 16 and 32, respectively. Require that both runs find
at least four positive ordered ordinates, with their first four
agreeing within 1e-6. Use the finer run's fourth ordinate. Record
both sequences and the functional-equation diagnostic. As a check
of the reference configuration, run it on the four old archive
states from the published zero table and compare all first four
ordinates. The reference is a numerical critical-line search.
Agreement across meshes helps detect missed crossings.

Score the **fourth prime ordinate** only after identity is fixed by
the first three roots. Compare it to the independent fourth for the
matched wave label. A correct fourth prediction in the primary tally
requires a correctly identified state, usable reference, complete
prediction and absolute error at most .03. Forecast at least 19/22
end to end. Report fourth-ordinate errors for both views, the
conditional count on correctly identified states and any missing
reference or prediction. Also report the arithmetic fourth error on
all true labels as a diagnostic, including states the matcher misses.
Keep maximum and median errors without changing the margin.

The finite panel tests portability within the odd level-one model.
The reference estimates analytic critical-line zeros with rounded
input, and a separate validated zero count would be needed to
prove completeness.

carrier: catalytic_tape
geometry: three-root state correspondence and a separate fourth prediction
tape-native loop: borrow, encode, sense, uncompute, restore and compare
repro: python3 -B evaluate.py --check
hardware dependency: none
