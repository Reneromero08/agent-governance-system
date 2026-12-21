"""Lock answer encoding and the seven-batch capacity inequality.

FRAME: readout
OFF-FRAME: inferring a reachable interference space and constructing a complete correction
CARRIER: catalytic_tape
REPRO: python3 -B audit_weir.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating measurements from the geometry of failed controls
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact linear software bench, no hardware claim
"""
from afterword_proof import verify


if __name__=='__main__':
    assert __debug__
    verify('Weir','e92dba5512697874857547b3ed4a20e71220ae1367221116754b8d636faace1d',
           5,'< 4*3^47','< 4*3^40')
