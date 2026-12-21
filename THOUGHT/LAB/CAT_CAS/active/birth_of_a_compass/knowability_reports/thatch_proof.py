"""Verify the locked semantics of the selected Thatch machine.

FRAME: readout
OFF-FRAME: deciding which policy wins under future rollout choices
CARRIER: catalytic_tape
REPRO: python3 -B thatch_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating instruments from unresolved decisions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim
"""
from afterword_proof import verify


if __name__=='__main__':
    assert __debug__
    verify('Thatch','fa235c330945de97021736c91dcff3bdd4a913bb25bfd2058f1fbf899e3ef0ed',
           6,'\u00aclamp E t y','lamp E t y')
