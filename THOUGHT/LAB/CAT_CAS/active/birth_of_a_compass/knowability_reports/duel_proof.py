"""FormalGen statement lock for Duel.

FRAME: readout
OFF-FRAME: opaque sequential finite controllers and competing orders
CARRIER: catalytic_tape
REPRO: python3 -B duel_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, making experiments from rival explanations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software only, fixed-order streaming promise
"""
from afterword_proof import verify


if __name__=='__main__':
    assert __debug__
    verify('Duel','4b1a180f226d37858f0f350eaf5fa4b847c9f7a7a9b3e523306278d1a8741bbf',
           5,'= D (suffix.foldl act state) a := by','= D state a := by')
