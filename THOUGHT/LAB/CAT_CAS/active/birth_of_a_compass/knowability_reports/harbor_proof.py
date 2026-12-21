"""Check locked decision obstruction statements.

FRAME: readout
OFF-FRAME: deciding which pooled sensor to buy after a stream of readings
CARRIER: catalytic_tape
REPRO: python3 -B audit_harbor.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, self-generated control distinctions and transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software relay, no hardware claim
"""
from afterword_proof import verify


if __name__=='__main__':
    assert __debug__
    verify('Harbor','33740ae7cc15acd667bfbcc0b6cc46c7fd1aba13ae7f3fca96abde7b58641b5c',
           4,'one a = b','one a = a')
