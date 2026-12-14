"""Regenerate both edits and counterfactual trials with a fresh process at each boundary.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, choose between tied tests and discover which combinations an observation forgets
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference with directed markings and anonymous detector interventions
"""
from pathlib import Path
from hashlib import sha256
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
CMP = "440aaa13e442a87d0f7433d2acde341285992e22cb3bbb813be68fc07755806f"
FLOW = "4ba5c1fbb8d3330c59c6ef793426bc16474c43e5fe95fa2b29641f8b892fb834"
PERIOD = "c0c4c13938aeb0593efcf596cad3b41a5ab4664eb9bd97711929fbde71c16818"
TRAINING = {"substitutions.holo":"1bc3d448f3bc9ce4a3d42bd45c380a1b52a235d4ba07f315fd1a21973373d46e",
            "comparison.holo":CMP,"flow.holo":FLOW,
            "flow.json":"d814e9945e703ae6a5ed7b70e4830dd2ad1ba4fc6f48e9e1e077348239ead054",
            "questions.holo":"7aa661fb1c205f6d4ccc5e39532722190fc39e5c1ba45b7a5625901c953a31ec",
            "congruence.holo":PERIOD}


def verify(name,pin):
    if sha256((ROOT/name).read_bytes()).hexdigest()!=pin:
        raise ValueError("Unexpected payload "+name)


def run(script,*args):
    subprocess.run([sys.executable,"-B","-s","-u",script,"check",*args],cwd=ROOT,check=True)


def training():
    for name,pin in TRAINING.items():
        verify(name,pin)
    for args in (("intervene.py",),("remember_relation.py",),("flow_proposals.py",CMP),
                 ("flow_score.py",FLOW),("observe.py",),("learn_period.py",)):
        run(*args)


if __name__=="__main__":
    training()
