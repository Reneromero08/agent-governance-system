"""Verify the general nonstar limit and a forbidden statement change.

FRAME: readout
OFF-FRAME: recovering anonymous station memberships from source contacts
CARRIER: catalytic_tape
REPRO: python3 -B atoll_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesizing rules that challenge local explanations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite path banks, no hardware claim
"""
from afterword_proof import verify


if __name__=='__main__':
    assert __debug__
    verify('Atoll','4e94b3e5c54970861714dc7b0c12675357874d7a0ff7a96c7a79558a6e31c594',
           5,'(d+1)*d+1 := by','(d+1)*d := by')
