"""Lock and check the two-frame obstruction.

FRAME: readout
OFF-FRAME: reconstructing an unknown linear response before irreversible interference
CARRIER: catalytic_tape
REPRO: python3 -B audit_quay.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, deriving future experimental access from paid responses
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact rational software instrument, no hardware claim
"""
from afterword_proof import verify


if __name__=='__main__':
    assert __debug__
    verify('Quay','8bc8970b16c992111bd3a21f576450eb33294ce7f461ef96669b3d3cfd1db73f',
           5,'a + z + (b - z)','a + z + (b + z)')
