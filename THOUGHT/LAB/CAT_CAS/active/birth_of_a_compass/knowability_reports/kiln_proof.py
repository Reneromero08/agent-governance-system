"""Verify the agreed-build, monotonicity and closure lemmas.

FRAME: readout
OFF-FRAME: anonymous finite recipe systems with binary product descriptions
CARRIER: catalytic_tape
REPRO: python3 -B audit_kiln.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, using a learned consequence to generate another experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded software services, no hardware claim
"""
from afterword_proof import verify


if __name__=='__main__':
    assert __debug__
    verify('Kiln','e42c9ce24dd63c9da9da96b219eac45a6d64e2d8e081125664723824ffb4d66e',
           4,'new g \u2192 old g','old g \u2192 new g')
