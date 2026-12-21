"""Verify the closure and common test lemmas with a locked statement check.

FRAME: readout
OFF-FRAME: identifying an original state from destructive experiments
CARRIER: catalytic_tape
REPRO: python3 -B audit_reprise.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, turning observational partitions into new experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software models, no hardware claim
"""
from afterword_proof import verify

if __name__ == '__main__':
    assert __debug__
    verify('Reprise','347b1acaed08b2e45591e8a20d878be6ccc4c425f3843b9a53091777f301b48e',
           4,'finer p q) :','finer q p) :')
