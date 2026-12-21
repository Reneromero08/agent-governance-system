"""Check the saturation, collision and uniqueness statements.

FRAME: readout
OFF-FRAME: aggregate observations on renewable binary product networks
CARRIER: catalytic_tape
REPRO: python3 -B audit_chorus.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inventing projections from conflicts and testing their limits
BRANCH_STATUS: OPEN
OFF_MOONSHOT: new software instrument, no hardware claim
"""
from afterword_proof import verify


if __name__=='__main__':
    assert __debug__
    verify('Chorus','fe1710f6cc884b0545a6aa55020863a52f84d3662e7d1ef51110fb553ed83768',
           4,'fee x false','fee x true')
