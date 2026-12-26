"""Replay emitter.py with a corrected numerical summation capacity, keeping every input.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: test level descent and separate committed dilation rivals with spatial measurements
OFF-FRAME: holomorphic weight-one congruence cusp forms, common prefix and spatial access
"""
from shared import *
import emitter


if __name__=="__main__":
    text=Path("emitter.py").read_text()
    body=text[text.index("def theta(z):"):text.index("def distortion(")]
    need(body.count("500000")==2,"range update")
    exec(compile(body.replace("500000","800000"),"theta_capacity","exec"),vars(emitter))
    emitter.emit()
