"""Reissue the occupied 301 dual for all 171 low odd coordinates.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error certify.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one certified odd eigenline, Hecke transport and infinite gas
OFF-FRAME: theory using supplied Hecke operators on a previously occupied window
"""
import hashlib
import json
from pathlib import Path
import sys

BASE = Path("../picard_tail301").resolve()
OCC = Path("../picard_occupancy").resolve()
PINS = {
    BASE/"proof301.py": "ca20bced8b8b211f0a59e17caa18175ad4ff3095539de8a122fbadef25b1fc87",
    BASE/"centers301.json": "45e17186b56554600e08dbc54e856039c222cb23c4e0f90fba8e4c6da773ee03",
    OCC/"isolation.json": "0b2734cba48d5ac8eda9838abced53cfc04dfea374de04a92691e24fae6f0f48",
    OCC/"result.json": "0a1bb0eb88bb5c1fc0e9e38fb6cb7375039dc8a14e815a3cea2717c926398c87",
}


def check(test, why):
    if not test:
        raise ValueError(why)


def certify():
    for path, value in PINS.items():
        check(hashlib.sha256(path.read_bytes()).hexdigest() == value, str(path))
    sys.path.insert(0,str(BASE))
    import proof301 as p
    p.ctx.prec, p.ctx.threads = 512, 1
    center = json.loads((BASE/"centers301.json").read_bytes())[0]
    saved = json.loads((OCC/"isolation.json").read_bytes())
    check(center == saved["center"] and saved["power"] == 10, "wrong level")
    inputs, panels, der, fees, shell, pair = p.geometry()
    A, _ = p.equations(center,inputs,panels)
    duals = p.dual_fees(A,p.proposal(A),der,pair)
    old = p.IDS
    try:
        p.IDS = list(range(p.L))  # only changes which bounds are returned
        info = p.close(duals,fees,shell,10)
    finally:
        p.IDS = old
    ratios = info["ratios"]
    check(info["supBound"] == 334 and len(ratios) == 171, "closure")
    check([ratios[i] for i in old] == saved["ratios"], "target signs drift")
    return dict(center=center, scale=p.Q,
                rows=[[a,b,*interval] for (_,a,b),interval in
                      zip(p.MODES[:p.L],ratios,strict=True)])


if __name__ == "__main__":
    result = certify()
    if sys.argv[1:] == ["--check"]:
        check(result == json.loads(Path("odd.json").read_bytes()), "dual drift")
        print("171 intervals reproduced")
    else:
        check(len(sys.argv) == 1, "usage [--check]")
        print(json.dumps(result, separators=(",",":")))
