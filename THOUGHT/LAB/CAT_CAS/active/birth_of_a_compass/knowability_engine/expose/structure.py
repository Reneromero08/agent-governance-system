"""Post-forecast checks. A square law is useful only with a separating input.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from itertools import permutations
import json
import sys
import numpy as np
from access import HERE, inputs, check


def classify(e, g):
    matrix, labels, costs, sites = inputs(e["spec"])
    eye = np.eye(len(sites), dtype=int)
    cols = list(zip(*e["proposed"]))
    identities = []
    for i, j in permutations(range(len(matrix)), 2):
        # Look for T_i^2 = 2I + T_j or 4I + 2T_j as applicable.
        a, b = (2, 1) if isinstance(e["spec"], int) else (4, 2)
        if not np.array_equal(matrix[i] @ matrix[i], a*eye + b*matrix[j]):
            continue
        same = next(([s, t] for s in range(len(sites)) for t in range(s)
                     if cols[i][s] == cols[i][t]), None)
        if same:
            s, t = same
            check(cols[j][s] == cols[j][t], "false square tie")
            if isinstance(e["spec"], int):
                # Confirm repeated signatures in the exact folded phase data.
                o = sites.index(0)
                for coord in [i, j]:
                    k = sites[int(matrix[coord][o].argmax())]
                    check(g["binding"][s][k] == g["binding"][t][k], "phase tie")
        identities.append([i, j, same])
    good = [sorted((i, j)) for i, j, pair in identities if pair is None]
    expected = min(good, key=lambda ids: (sum(costs[i] for i in ids), ids)) if good else None
    if len(e["selected"]) == 2:
        check(e["selected"] == expected, "quadratic baseline")
    else:
        check(expected is None, "unexpected square solution")
    if e["spec"] in [4027, 37363]:
        k = 3 if e["spec"] == 4027 else 5
        check(all(t % k == 0 for row in g["binding"] for t in row), "exponent")
    return dict(spec=e["spec"], simple=expected, identities=identities)


if __name__ == "__main__":
    F, G = [json.loads((HERE/s).read_text()) for s in ["forecast.json", "sealed.json"]]
    result = [classify(e, g) for e, g in zip(F, G, strict=True)]
    print("square successes", sum(bool(x["simple"]) for x in result),
          "identities preserving a tie", sum(pair is not None for x in result
                                               for _, _, pair in x["identities"]))
    encoded = json.dumps(result, separators=(",", ":"))+"\n"
    path = HERE/"structure.json"
    if sys.argv[1:] == ["--record"]:
        with path.open("x") as f:
            f.write(encoded)
    elif path.read_text() != encoded:
        raise ValueError("structural audit drift")
