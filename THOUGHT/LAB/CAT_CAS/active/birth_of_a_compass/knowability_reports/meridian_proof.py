"""Check the local conditional inference rules and reject a changed statement.

FRAME: readout
OFF-FRAME: anonymous binary diagnosis with individually paid reference cells
CARRIER: catalytic_tape
REPRO: python3 -B audit_meridian.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discovering coordinates from anonymous cuts and checking their consequences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software models, no hardware claim
"""
from afterword_proof import verify


if __name__ == '__main__':
    assert __debug__
    verify('Meridian','19f2c77eca817824c9831fca57e5dfcf6a9fa3e9e5fb0d6a4eeee31dd6532bc4',
           4,'q y = !b := by','q y = b := by')
