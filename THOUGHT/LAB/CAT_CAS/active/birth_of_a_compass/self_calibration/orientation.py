"""Census of noiseless orientation signatures and observational equivalences.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 instrument calibration and Q34 transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from itertools import product

from calibration import ROLES, ROUTES


def orientation_table():
    table = []
    for truth, mask in product(range(2), range(8)):
        f, d, q = [(mask >> j) & 1 for j in range(3)]
        apparent = truth ^ q
        outputs = dict(unchecked=apparent, familiar=f ^ apparent, new=d ^ apparent,
                       diagnose=d ^ apparent, guard=d ^ apparent if f == d else None)
        table.append(dict(truth=truth, mask=mask, observed=[f, d, apparent], outputs=outputs))
    return table


def summarize(rows):
    out = {}
    for name, route in ROUTES.items():
        groups = {}
        for r in rows:
            signature = tuple(r["observed"][ROLES.index(role)] for role in route)
            groups.setdefault(signature, set()).add(r["truth"])
        answered = [r for r in rows if r["outputs"][name] is not None]
        out[name] = dict(signatures=len(groups), ambiguous=sum(len(v) > 1 for v in groups.values()),
                         answered=len(answered), correct=sum(r["outputs"][name] == r["truth"]
                                                            for r in answered))
    return out


def census():
    rows = orientation_table()
    families = dict(unrestricted=range(8), uniform=(0, 7), same_on_new=(0, 1, 6, 7),
                    familiar_matches_query=(0, 2, 5, 7), target_only=(0, 4))
    return dict(rows=rows, families={k: summarize([r for r in rows if r["mask"] in v])
                                    for k, v in families.items()})
