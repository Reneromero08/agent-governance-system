"""Verify the containment and one-recipe redirection lemmas.

FRAME: readout
OFF-FRAME: bounded discovery in finite anonymous production networks
CARRIER: catalytic_tape
REPRO: python3 -B audit_graft.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, separating learned applicability from physical access
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software models, no hardware claim
"""
from afterword_proof import verify


if __name__=='__main__':
    assert __debug__
    verify('Graft','1064c12b4e4832bf47cac775a849f4562420fd08a7ebe360089200d52345149a',
           3,'Can b g v) : Can b f v','Can b g v) : Can b g v')
