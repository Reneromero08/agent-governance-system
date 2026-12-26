"""Lock the forecasts from the calibration-only process.
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: explicitly labeled lessons, one unlabeled packet per call.
VERIFICATION INPUTS: row shuffles and missing-column controls only.
"""
from pathlib import Path
import hashlib
import json
import subprocess
import sys

from bank import PANEL, packet, lessons, check

HERE = Path(__file__).resolve().parent


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def infer(messages):
    output = subprocess.run([sys.executable, "-I", "-B", str(HERE/"infer.py")],
                            input="\n".join(map(encode, messages)), text=True,
                            capture_output=True, timeout=45)
    if output.returncode:
        raise ValueError(output.stderr)
    return list(map(json.loads, output.stdout.splitlines()))


def canonical(record, order):
    return sorted((order[int(parent)], sorted((order[i], w) for i, w in group))
                  for parent, group in record["links"].items())


def case(d, f, rule):
    matrix, order, cost = packet(d, f, 61483)
    again, other, _ = packet(d, f, 75791)
    a, = infer([dict(matrix=matrix, rule=rule)])
    b, deletion = infer([dict(matrix=m, rule=rule)
                         for m in (again, [v[1:] for v in matrix])])
    check(canonical(a, order) == canonical(b, other), "relations changed")
    check(a["plans"] == b["plans"], "policy changed")
    check(deletion == {"abstain": "uncovered row"}, "silent coverage loss")
    signature = sorted(sorted(w for _, w in group) for group in a["links"].values())
    return dict(archive=[-d, f], calibration=cost, shuffled=True, deletion=deletion,
                input_sha256=hashlib.sha256(encode(matrix).encode()).hexdigest(),
                shape=signature, forecast=a)


def freeze():
    data = list(lessons())
    rule, = infer([{"lessons": data}])
    print("retained", rule, flush=True)
    rows = [case(d, f, rule) for d in PANEL for f in [1]+PANEL[d]]
    check(rows[1]["shape"] == rows[2]["shape"] and
          rows[1]["forecast"]["plans"] == rows[2]["forecast"]["plans"], "47 fork")
    for r in rows:
        plan = r["forecast"]
        print(r["archive"], plan["ratio"], plan["possibilities"],
              [v["depth"] for v in plan["plans"].values()])
    return dict(training=data, rule=rule, panels=rows)


if __name__ == "__main__":
    obj = freeze()
    dst = HERE/"forecast.json"
    if sys.argv[1:] == ["--record"]:
        with dst.open("x") as file:
            file.write(encode(obj)+"\n")
    elif sys.argv[1:] != ["--check"] or obj != json.loads(dst.read_text()):
        raise ValueError("sealed release drift")
