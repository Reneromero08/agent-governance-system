"""Check conditional identities and lock theorem statements.

FRAME: readout
OFF-FRAME: integer observations with diminishing returns
CARRIER: catalytic_tape
REPRO: python3 -B cofactor_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discovering equivalences before measuring extensions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
"""
from afterword_proof import verify


if __name__ == '__main__':
    assert __debug__
    verify('Cofactor','dd83872d5ee36049d256df6262008e301b1f87d344d4b991124bed5883c79ece',
           5,'g x = f x','g x = g x')
