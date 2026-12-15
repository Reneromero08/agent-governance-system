"""Blind the fee vocabulary after acquisition, then refit without changing induction.

FRAME: bridge
CONSTRUCTION INPUTS: purchased arm, site and bill from failed prefixes and inherited instructions
VERIFICATION INPUTS: sealed suffixes, opposite arms, exact solver results and rollback
CARRIER: catalytic_tape
REPRO: python -B run44.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesize a reusable observation rule from the 17 blind bags
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, preexisting compiler and a bounded language
"""
import json
from random import Random
import subprocess
import sys

from evidence44 import HERE, require, training
from induct44 import decode
from run44 import fetch


def refit():
    inherited = (16,96,56,1)
    trails, _ = training(inherited)
    vocabulary = list(range(1024))
    Random(440041).shuffle(vocabulary)
    anonymous = [[(a,s,vocabulary[f]) for a,s,f in trail] for trail in trails]
    fitted = subprocess.run([sys.executable,"-I","-B",str(HERE/"induct44.py")],
            input=json.dumps([anonymous,inherited]),text=True,stdout=subprocess.PIPE,check=True)
    log = json.loads(fitted.stdout)
    prog, gate = decode(log["code"],inherited)

    # Only the following comparison has access to the previous winner.
    previous, _ = fetch("search44")
    old, before = decode(previous["fit"]["code"],inherited)
    def unmask(op):
        polarity, key = divmod(op,4096)
        if key >= 2048:
            key = 2048+vocabulary.index(key-2048)
        return 4096*polarity+key
    restored = (prog[0],*sorted(unmask(v) for v in prog[1:]))
    require(log["input_digest"] != previous["fit"]["input_digest"],"unchanged labels")
    return dict(anonymous_program=prog, gate=gate, restored=restored,
                same=(restored,gate)==(old,before),work=log["costs"])


if __name__=="__main__":
    print(refit())
