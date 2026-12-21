"""Check the formal access and falsification lemmas.

FRAME: readout
OFF-FRAME: binary switch settings and a unate residual alarm
CARRIER: catalytic_tape
REPRO: python3 -B slope_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, using acquired order to generate the next audit
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software controllers, no hardware claim
"""
from afterword_proof import verify


if __name__=='__main__':
    assert __debug__
    verify('Slope','0408c22e9cd1f4929f092719db37bce96f21e0107c89760cc6d8abfbf7f711e9',
           5,'C f \u2227 agrees world f t := by','agrees world f t := by')
