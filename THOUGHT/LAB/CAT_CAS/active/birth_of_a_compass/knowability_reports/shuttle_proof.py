"""FormalGen statement locks for rule transport and competing evaluation orders.

FRAME: readout
OFF-FRAME: finite opaque operations and one writable register
CARRIER: catalytic_tape
REPRO: python3 -B shuttle_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesizing reusable updates from conflicting histories
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
"""
from afterword_proof import verify


if __name__=='__main__':
    assert __debug__
    verify('Shuttle','40a19901c503492294bdb2bee7289a861c99d4df8319dfb5a8a3cd61db4cc7db',
           4,'(p.foldl step x) (q.foldl step y) := by','x (q.foldl step y) := by')
