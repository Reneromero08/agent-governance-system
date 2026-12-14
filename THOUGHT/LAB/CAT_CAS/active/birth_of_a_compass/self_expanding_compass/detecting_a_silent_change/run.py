"""Reproduce the constructed sources, all decisions and the conditional switch calculation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, seek a change invisible to incumbent searches and measure the value of an informative order
BRANCH_STATUS: OPEN
OFF_MOONSHOT: a two-draw finite identity model of partial search
"""
import json
import subprocess
import sys

from silent import ROOT,PREV,check,digest

sys.path.insert(0,str(ROOT.parents[4]))
from CAT_CAS._lib.compass_verification import proof
from FORMALGEN.formalgen import extract_locked_skeleton,verify_repair_preserves_lock


PINS = {"sources.holo":"80da341ddf401e5e1bdf9a81cd03945de063afe6ecd03f587e19b9363a9fb064",
        "trees.json":"b45a6dce5ccb98c3091f5e272ba3ef88ada1422f65853f6dad1f3bcd38d96062",
        "Switch.lean":"4ba02bbb5bbf5d5d2d96547c223eb8e4e8ab982b0935d8a82da7951c25c18e53"}


def verify():
    for name,pin in PINS.items():
        check(digest((ROOT/name).read_bytes())==pin,"Changed "+name)
    for script in ("silent.py","check_game.py"):
        subprocess.run([sys.executable,"-B","-s",script,"check"],cwd=ROOT,check=True)
    path = ROOT/"Switch.lean"
    source = path.read_text()
    frozen,lock = extract_locked_skeleton(source)
    check(frozen.count("PROOF_SLOT:")==3 and verify_repair_preserves_lock(frozen,source)[0],
          "Changed proof structure")
    vote = proof(path,["Switch.blind","Switch.expected","Switch.crossing"])
    tree = json.loads((ROOT/"trees.json").read_bytes())
    check(vote["sha256"]==PINS["Switch.lean"] and vote["status"]=="lean_kernel_verified" and
          tree["regions"]==[["1/2","5/6",194,190,[14]],["5/6","29/30",195,185,[14]],
                            ["29/30","1",196,156,[29]]],"Conditional audit failed")
    return dict(kernel=vote,lock=lock,pins=PINS,
                sources={p:digest((ROOT/p).read_bytes()) for p in ("silent.py","check_game.py","run.py")},
                inherited={p:digest((PREV/p).read_bytes()) for p in ("rank_orders.py","counting.py")})


if __name__=="__main__":
    check(sys.argv[1:] in (["check"],["record"]),"Invalid command")
    path = ROOT/"proof.json"
    data = (json.dumps(verify(),sort_keys=True,indent=2)+"\n").encode()
    if sys.argv[1]=="record" and not path.exists():
        with path.open("xb") as out:
            out.write(data)
    check(path.read_bytes()==data,"Verification drift")
    print("proof.json",digest(data))
