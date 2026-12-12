# PARI reference initialization

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B evaluate.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer of a five-prime fingerprint and external numerical zero comparison
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical comparison on a finite set of published odd Maass forms

The protocol and five-prime predictions were committed as
`10bc2736` and `02e43e2d` before computing reference zeros.
During the published benchmark calibration, PARI/GP 2.17.3
failed to initialize three of the four old benchmark states at
128 working bits. Both a direct search and explicit initialization
showed the same failure (`impossible inverse in gdiv`).
The 96- and 144-bit initializations succeeded on the four archive
inputs.

Use 96 and 144 bits, respectively, for the two previously specified
mesh divisors. For an interpreter error or timeout, retry the coarse
mesh at 88 then 104 bits and the fine mesh at 152 then 112 bits.
Retain failed attempts. Take the first successful attempt per mesh
and apply the original agreement rule. A numerical discrepancy
between completed searches is a recorded reference failure. Keep the
same reference implementation, input, window, mesh spacings,
agreement tolerance and all prediction criteria.

This amendment follows old benchmark troubleshooting and precedes
any new-band zero computation.

carrier: catalytic_tape
geometry: two independent mesh scans of the numerical reference
tape-native loop: borrow, encode, sense, uncompute, restore and compare
repro: python3 -B reference.py --check
hardware dependency: none
