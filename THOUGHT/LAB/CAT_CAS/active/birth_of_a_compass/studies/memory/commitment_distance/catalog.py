"""Compile the frozen threshold predictions and controls into distinct question policies.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B transfer.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 transfer of query timing to unseen activation thresholds
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from hashlib import sha256
import json

from paths import BASES, HOME, NEVER, TEST, require

PIN = "fdda811e4c8afeaf640a195def87c540d9e2b6ee6447a49a06fe968375bd7f61"
OTHER = {3: 9, 7: 3, 9: 7}


def catalog():
    raw = (HOME / "fit.json").read_bytes()
    require(sha256(raw).hexdigest() == PIN, "Fit has changed")
    fitted = json.loads(raw)["weighted"]
    learned = dict(zip(TEST, fitted["affine"]["test"], strict=True))
    fixed = dict(zip(TEST, fitted["constant"]["test"], strict=True))
    return {t: dict(learned=learned[t], constant=fixed[t], fixed4=4, before=t-1, wait=t,
                    always=0, never=NEVER, wrong_learned=learned[OTHER[t]], wrong_before=OTHER[t]-1)
            for t in TEST}


def canonical(base, k):
    # Immediate challenge never consults a fallback.
    return ("random" if k == 0 else base, k)


def routes():
    return sorted({canonical(f, k) for f in BASES for row in catalog().values() for k in row.values()})
