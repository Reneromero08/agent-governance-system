"""Recover the experiment in new processes and check every frozen artifact.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn what makes a partial search informative and use that model to change the search order
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite search orders in a binary measurement language
"""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
FIRST = "4c8af4a1b0c0f6dd0e3cc3e2256aa3a5fda0e77683cca2ae5889dd723eeb68c1"
SECOND = "3ba48925c971664af77f8c79b4bbad89c77b45c83ab57f500d803ef72278a3fa"
PINS = {
    "order.holo":"bd1a32352db4688cfec57aef16a188c8b5908f6468fd4699fccedc448b8b74d5",
    "answers0.holo":FIRST,
    "answers1.holo":SECOND,
    "results.json":"348aefb005e61dba3f306c2749602a0b83ff966b53aa3e8e8147247f32f3959a",
    "placement.json":"fff707602f21e71ad1a696c9e0dfed7b6219ac50d2882c05daead37619be9138",
    "split.json":"dda724d73b9ce2657147b3b77b9ba960ea1bd5b85569db5a5184f38eea7cc853",
}


if __name__=="__main__":
    if sys.argv[1:]!=["check"]:
        raise ValueError("Use python -B run.py check")
    for name,pin in PINS.items():
        if sha256((ROOT/name).read_bytes()).hexdigest()!=pin:
            raise ValueError("Changed "+name)
    for cmd in (["embed_order.py","check"],["apply_order.py","check","0"],
                ["apply_order.py","check","1"],["inspect_transfer.py","check",FIRST,SECOND],
                ["verify_placement.py","check"],["split_bound.py","check"]):
        subprocess.run([sys.executable,"-B","-s","-u"]+cmd,cwd=ROOT,check=True)
    print("Reproduced the learned orders, coverage, numerical results and proof checks.")
