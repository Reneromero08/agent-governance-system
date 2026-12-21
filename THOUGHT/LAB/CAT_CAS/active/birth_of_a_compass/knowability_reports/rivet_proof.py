"""Lock the counting theorem, growth, escape and context implications.

FRAME: readout
OFF-FRAME: complete prediction from anonymous machine checkpoints
CARRIER: catalytic_tape
REPRO: python3 -B audit_rivet.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, deriving the cost of certifying a new observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software services with a supplied checkpoint comparator
"""
from afterword_proof import verify


if __name__=='__main__':
    assert __debug__
    verify('Rivet','027ad38e1ed68eb0affe3f49bfcd23c7ff86ca65174fbc0dc9ecce57c5a9096c',
           5,'n + p := by','n + p + 1 := by')
