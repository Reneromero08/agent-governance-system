"""Replay the all-phases impossibility theorem with the current FormalGen and the Lab Lean pin.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify_disk224.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 bound a single hidden coordinate before purchasing readings
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one normalized Euler factor with an arbitrary known multiplier
OFF-FRAME: comparison of response transcripts over a normed field
"""
import subprocess

from digitbase import HERE, finish, options, pins, require
from order212 import engine
from theory194 import proof
from verify188 import find_lean_binary

LAWS = ("radius","small","factor","center","spread","indistinguishable",
        "cancelScale","poles","commonReading","incompatible","noUniformEstimator")


def run(args):
    out = "verify_disk224.json"
    require(not args.write or not (HERE/out).exists(),"Existing disk proof")
    src = pins("verify_disk224.py","GasDisk.lean","theory194.py","verify188.py","order212.py")
    before = engine()
    ver = subprocess.check_output([find_lean_binary(),"--version"],text=True).strip()
    require("version 4.35.0," in ver,"Wrong kernel")
    cert = proof("GasDisk",LAWS)
    require(before==engine() and cert["status"]=="lean_kernel_verified","Engine or proof failure")
    print(ver,cert["status"],len(cert["dependencies"]),cert["lock_sha256"])
    finish(out,src,args.write,engine=before,version=ver,certificate=cert,
           scope="Normalized Euler responses at +/-1/25. Any estimator of a scaled transcript. "
                 "Field with the stated absolute-value laws, every nonzero background, "
                 "p>=37 and p^5 times each squared magnitude <=1. "
                 "The complex exponential specialization is on paper. No automorphy claim.")


if __name__=="__main__":
    run(options(__doc__))
