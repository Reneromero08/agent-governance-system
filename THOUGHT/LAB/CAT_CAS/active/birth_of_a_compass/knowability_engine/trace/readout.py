"""OFF-FRAME. Resolve a value from exactly one complex reading.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from fractions import Fraction
import math
import json
import sys

from design import design, phase, SIGMA


def read(kind, point, radius, value):
    cfg = design(kind)
    if not (cfg["certified"] and point == complex(SIGMA, cfg["ordinate"])
            and 0 <= radius <= Fraction(cfg["radius"]) and math.isfinite(abs(value))):
        return None
    _, rotate, signed = phase(2, 3, 4)
    z = (value-int(kind == "wave")) * rotate
    x = z.real * 2**SIGMA
    y = z.imag * 4**SIGMA / signed
    return dict(x=x, y=y, decision="F" if abs(x) > .125 or y < 0 else "G",
                low_only="F" if abs(x) > .125 else "G")


if __name__ == "__main__":
    # No row identifiers or supply-side data. Independent calls, no shared history.
    for line in sys.stdin:
        kind, sigma, t, rad, re, im = json.loads(line)
        print(json.dumps(read(kind, complex(sigma, t), Fraction(rad), complex(re, im))))
