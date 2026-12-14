"""Address saved scalars individually. Prepare byte positions once, offline.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh offset242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover islands of possible probe 7 conflicts without ordering the estimates
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds
"""
import json
import re
from peel227 import HERE, digest, encoded, mode, need, save


def offsets():
    raw = (HERE/"sample242.json").read_bytes()
    source = json.loads(raw)
    need(source["heights"][-1]==14, "Height changed")
    entries = []
    for match,row in zip(re.finditer(rb'"seed": "([.0-9]+)",\s+"values": \{\s+"amp": \[(.*?)\],\s+"one":',
                                     raw,re.S),source["rows"],strict=True):
        cells = list(re.finditer(rb'-?[0-9]+',match[2]))[-4:]
        need([int(m[0]) for m in cells]==row["values"]["amp"][-1] and
             row["seed"]==match[1].decode(), "Address drift")
        entries.append([row["seed"],[[match.start(2)+m.start(),len(m[0])] for m in cells]])
    return dict(source=digest(raw),rows=entries)


if __name__=="__main__":
    save("offset242.json",encoded(offsets()),mode())
