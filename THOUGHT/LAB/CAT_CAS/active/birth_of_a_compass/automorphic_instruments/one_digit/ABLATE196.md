# Where does the gas accuracy come from?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B ablate196.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros

This is a follow-up after reading the [ratio scores](t196_gas_score.json).
The original and corrected waves have very similar errors, even
though the corrected estimate at 47 reduced mean squared error
over twentyfold. Keep all seven tasks, both reference meshes
and both original scores intact.

* Hold the shared fit's spectral parameter fixed. Rebuild each
  of its 1025-sample waves with the same contour, clipping,
  quantization and grid. Require the full fifteen-weight reconstruction
  to match the frozen integers byte for byte.
* Leave out 47, then 43 as well, then all three predicted
  weights. Also remove 37, then 31 and so on down through 23,
  keeping at least eight prime readings. Use all products of
  the retained primes through term 47. The spectral fit still
  used all twelve input primes. These are interventions on the
  last reconstruction step only.
* At each retained prefix, compare with a direct Dirichlet
  sum on exactly the same 47 coefficients. As a parameter
  control repeat the twelve-weight wave at fitted parameter
  plus .01, the earlier local step budget.
* Predict the twelve-weight wave keeps maximum relative error
  below .00001 and beats its direct sum in every state's worst
  error. Predict the .01 parameter change loses the .00001
  threshold on at least one state. Compare 12 and 15 directly
  without a reference and report sensitivity to the integration
  meshes. This uses the known panel and does not measure the
  minimum input budget for discovering a state.

carrier: catalytic_tape
geometry: sensitivity of gas ratios to the final weight list and spectral parameter
tape-native loop: borrow, restore, truncate the reconstruction, compare the same moments
repro: python3 -B ablate196.py --check
hardware dependency: none
