"""Check the formal components of the sparse completeness argument.

FRAME: readout
OFF-FRAME: sparse interventions on hidden finite controllers
CARRIER: catalytic_tape
REPRO: python3 -B peel_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating order constraints from failed predictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software controllers, no hardware claim
"""
from afterword_proof import verify


if __name__=='__main__':
    assert __debug__
    verify('Peel','66f7e32805835bbd094154661b3cd1ca750cca057c4e69dd9be4025cdb7594c0',
           4,'after (state b) := by','after (state a) := by')
