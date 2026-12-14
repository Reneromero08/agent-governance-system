# How many readings does one sign require?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, find how many readings determine a target sign when other coefficients stay unknown
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite classical measurement models, with phase access supplied before folding

Follow the last question in *The Geometry of Knowability* and the
[Wall 0 bridge](../../../c_wall_0_dihedral/wall0_split228_phase_bridge.py)
at 107d0f3b. The bridge counts the measurements needed for all
coefficients. Here the requested answer is only the sign of the
first sine coefficient. Keep a pair with identical observations and
different nuisance coefficients when a sign is certified.

This is an analytical prediction made after reading the bridge.
The signal and the phase access are supplied. No change to the
lifetime transfer protocol, training data or neural weights is allowed.

1. Use the exact single-mode scalar response in the bridge with an
   unknown positive gain common to the two measurements. Compare
   the old three phases, two opposite quadratures and the folded
   product. Count each conjugate pair once. Reproduce the original
   moduli, then independently test all moduli from 3 through 257
   excluding those four. Include reversed orientation and gain
   drift as failure controls.
2. In the bridge's linear response model allow arbitrary real
   coefficients through harmonic M and a free intercept. Search
   equally spaced grids, dropping positions with zero signed weight.
   Predict a minimum of M samples for even M and M+1 for odd M.
   Verify that projection on the first sine kills all other modes.
   Independently test the lower bound via the moment matrix and
   report an adaptive proof. Keep this linear model separate from
   the full nonlinear product with infinitely many harmonics.
3. Exercise all degrees 1 through 128 and include exact aliases
   when using a grid one step too short. Test withheld mixtures
   with arbitrary nuisance terms, both orientations and common
   additive offsets. Check conditional algebra with Lean through
   FormalGen and retain a reproducible restored record.

carrier: catalytic_tape
geometry: equivalent response families and a single signed projection
tape-native loop: store the rival unresolved functions and decoding law in a borrowed region, uncompute and compare SHA-256 digests
repro: python -B run.py check
hardware dependency: none
