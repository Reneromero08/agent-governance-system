"""Verify the locked span and timing lemmas.

FRAME: readout
OFF-FRAME: active identification and control of a hidden linear plant
CARRIER: catalytic_tape
REPRO: python3 -B audit_wake.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inventing predictive coordinates from a single trajectory
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact software control, no hardware claim
"""
from afterword_proof import verify


if __name__=='__main__':
    assert __debug__
    verify('Wake','22fa2b568fec08c2600ef73b863b807163de1c596c2adbe5da28385bad975920',
           5,'t = d+k-1','t = d+k+1')
