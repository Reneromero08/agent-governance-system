"""Check Clasp structural arguments with FormalGen and Lean.

FRAME: readout
OFF-FRAME: one installed monotone cell on anonymous binary modes
CARRIER: catalytic_tape
REPRO: python3 -B clasp_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, when feedback changes the available language
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
"""
from afterword_proof import verify


if __name__ == '__main__':
    assert __debug__
    verify('Clasp','9563d98977c1c81262d6708b9b58184db55b63e278822c005e102126cb955c05',
           3,'rank x < limit)) := by','rank x < 0)) := by')
