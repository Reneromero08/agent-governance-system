"""Check the seven pinned supporting lemmas and a statement mutation.

FRAME: readout
OFF-FRAME: prediction on anonymous monotone switch services
CARRIER: catalytic_tape
REPRO: python3 -B audit_cedar.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, a learned experiment that generates its own successors
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim
"""
from afterword_proof import verify


if __name__=='__main__':
    assert __debug__
    verify('Cedar','3cfc816546bad97d6a430b8c2863fe9e335ca5ae6ee311e713bf7ffef27e3093',
           7,'xs.length < 2^k','xs.length <= 2^k')
