"""Full cold reproduction. The installed system Python supplies Stim to the isolated meter and audit.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, choose between tied tests and discover which combinations an observation forgets
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference with directed markings and anonymous detector interventions
"""
import subprocess
import sys

from replay_training import ROOT,PERIOD,run,training,verify

OBS = "6c7714344a09240085c6467fe165634f09687c7421f094d4ca59db8f89103002"
SCORE = "6869ebab321591d5f4733d154f7739ed0ab1ec7e3b1f8a04d83887a4994785d8"


if __name__=="__main__":
    if sys.argv[1:]!=["check"]:
        raise ValueError("Use python -B run.py check")
    verify("detectors.holo",OBS)
    verify("stim.json",SCORE)
    training()
    run("carry_detectors.py",PERIOD)
    subprocess.run(["python3","-B","-u","stim_audit.py","check",OBS],cwd=ROOT,check=True)
