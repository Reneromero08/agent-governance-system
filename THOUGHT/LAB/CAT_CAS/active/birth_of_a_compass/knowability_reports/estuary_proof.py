"""Lock the integer propagation and marginal ambiguity statements.

FRAME: readout
OFF-FRAME: reconstructing past populations after an irreversible handoff
CARRIER: catalytic_tape
REPRO: python3 -B estuary_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating and transferring relations between observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite populations of anonymous junctions, no hardware claim
"""
from afterword_proof import verify


if __name__=='__main__':
    assert __debug__
    verify('Estuary','43037cd86f672d8ec705d7c9e2d5e5f63e06ef66b128cb5485fc46fd81f3180a',
           6,'a-k \u2264 s-z','a-k \u2264 s+z')
