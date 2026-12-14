"""Generate a rule from one earlier collision before importing Study 242 code.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh discover242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 infer the geometry of packet collisions from a failure
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from rivals242 import learn

BASE = Path(__file__).resolve().parent
MODEL = "rival_model242.json"


def infer():
    # Earliest warning in the preceding nominal mixed panel. The first two
    # alternatives of its first colliding symbol are the entire teaching set.
    data = json.loads((BASE/"screen241.json").read_bytes())["results"]["mixed"]["details"]
    key = min(data,key=int)
    (_,u),options = data[key]["ties"][0]
    example = tuple((p,u) for p in options[:2])
    groups,profiles = learn(example)
    inputs = {k:sha256((BASE/k).read_bytes()).hexdigest()
              for k in ("rivals242.py","teach242.py","screen241.json")}
    return dict(inputs=inputs,source=int(key),example=example,groups=groups,
                profiles=[dict(formula=f,pairs=p) for f,p in sorted(profiles.items())])


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--check",action="store_true")
    args = cli.parse_args()
    model = infer()
    raw = (json.dumps(model,sort_keys=True,indent=1)+"\n").encode("ascii")
    if args.write:
        with (BASE/MODEL).open("xb") as f:
            f.write(raw)
    if (BASE/MODEL).read_bytes()!=raw:
        raise ValueError("Changed learner output")
    print(sha256(raw).hexdigest(),model["example"],len(model["groups"]),"classes")
    for entry in model["profiles"]:
        print(len(entry["pairs"]),entry["formula"])
