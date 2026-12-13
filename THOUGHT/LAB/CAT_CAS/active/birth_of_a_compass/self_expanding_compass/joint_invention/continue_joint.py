"""Reopen only the exact sealed set of discovery records on previously unseen cues.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, construct a joint phase observation from measured ambiguities
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible two-frame software decks with exact histograms
"""
from base_joint import mode
from present import run

BLIND = "d834c6289f382c4ea8f78c4e36f589bc1ef16c76fa15b229246873bf1eeb9819"


if __name__ == "__main__":
    run("resume", mode(), BLIND)
