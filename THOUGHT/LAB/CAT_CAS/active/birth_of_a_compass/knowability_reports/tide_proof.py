"""Check five pinned lemmas about competing processes and falsification.

FRAME: readout
OFF-FRAME: terminal predictions from anonymous one-step processes
CARRIER: catalytic_tape
REPRO: python3 -B tide_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inventing a paid departure from one-job optimality
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim
"""
from afterword_proof import verify


if __name__=='__main__':
    assert __debug__
    verify('Tide','2f4e39b3b36e530ecdab5908b8df88fa502710baec7ff0428eeb66624593b7f6',
           5,'saves f < k','saves f > k')
