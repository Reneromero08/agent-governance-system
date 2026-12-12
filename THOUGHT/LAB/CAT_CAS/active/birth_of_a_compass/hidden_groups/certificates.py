"""Post hoc check of early negative certificates and exact pulse collision risk.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B certificates.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 discovering which readings can calibrate one another
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from math import comb, prod
from pathlib import Path

from run import RECORDS
from observer import ALL, N, compatible, infer, select
from laboratory import TICKS, require


HERE = Path(__file__).resolve().parent
EXTRA = HERE / "certificates.json"
ROLES = (0, 0, 0, 0, 1, 1)


def risks(width):
    """With private fixed offsets, t ticks give 2^(t-1) equiprobable profiles."""
    codes = 2**(width-1)
    exact = Fraction()
    false_link = Fraction()
    pure = 0
    for groups in ALL:
        k = len(set(groups))
        exact += Fraction(prod(codes-j for j in range(k)), codes**k)
        if select(groups, ROLES) is not None:
            continue
        pure += 1
        a, b = len(set(groups[:4])), len(set(groups[4:]))
        # Distribute the a reference groups onto j distinct profiles. Count
        # surjections by inclusion-exclusion. Every query group must avoid them.
        safe = 0
        for j in range(1, min(a, codes)+1):
            onto = sum((-1)**i * comb(j, i) * (j-i)**a for i in range(j+1))
            safe += comb(codes, j) * onto * (codes-j)**b
        false_link += 1-Fraction(safe, codes**(a+b))
    return dict(codes=codes, expected_exact=float(exact/len(ALL)),
                expected_false_mixed_if_pure=float(false_link/pure),
                union_bound=min(1, comb(N, 2)/codes))


def unpack(record):
    return [[(int(x, 16) >> i) & 1 for i in range(TICKS)] for x in record]


def check_certificates(write=False):
    rows = [json.loads(line) for line in RECORDS.read_bytes().splitlines()]
    saved, stops, collisions = 0, Counter(), []
    for row in rows:
        require(row["valid"] and row["learned"] == row["roles"], "Invalid setup")
        pulses = unpack(row["pulses"]["pulse12"])
        roles = row["learned"]
        truth = tuple(row["groups"])
        early = None
        for n in range(1, TICKS+1):
            estimate = infer([bits[:n] for bits in pulses])
            family = compatible(estimate)
            require(truth in family, "True partition lost")
            if select(estimate, roles) is None:
                require(not row["solvable"] and all(select(p, roles) is None for p in family),
                        "False impossibility claim")
                if early is None:
                    early = n
            else:
                require(early is None, "A separated pair merged")
        decision, _, why, final, link, _ = row["outcomes"]["pulse12"]
        require((early is not None) == (why == "no_link"), "Changed refusal")
        if early is not None:
            stops[early] += 1
            saved += N*(TICKS-early)
        if truth != tuple(final):
            valid = link is not None and truth[link[0]] == truth[link[1]]
            collisions.append(dict(seed=row["seed"], true_link=valid, answer=decision,
                                   solvable=row["solvable"]))
    result = dict(risk={str(t): risks(t) for t in (4, 8, 12)}, collisions=collisions,
                  saved=saved, no_link_by_tick=dict(stops), negatives=sum(stops.values()),
                  source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                  records_sha256=sha256(RECORDS.read_bytes()).hexdigest())
    raw = (json.dumps(result, sort_keys=True, indent=2)+"\n").encode("ascii")
    if write:
        EXTRA.write_bytes(raw)
    require(raw == EXTRA.read_bytes(), "Certificate results changed")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    print(check_certificates(parser.parse_args().write))
