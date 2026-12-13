"""Retrospective higher-order checks at the largest integration and primary prediction discrepancies.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B mesh198.py --gp "$PARI_GP" --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal as D
from functools import partial
import subprocess
from unittest.mock import patch

from band198 import check, finish, options, pins, require
import gas_reference196 as gp
from score198 import numbers, errors, signature_ok

RULE = (256, 160, 48, 400, 256)


def discrepancy(row):
    a, b = row["searches"]
    zeros = max(abs(D(x)-D(y)) for x,y in zip(a["zeros"], b["zeros"], strict=True))
    return float(zeros), max(errors(row["ratios"][0], numbers(row["ratios"][1])))


def run(args):
    src = pins("mesh198.py", "gas_reference196.py", "score198.py", "gas196.py", *gp.LINKS,
               "direct.json", "catalogue.json", "results.json", "short.json", "fourths.json")
    bank = check("direct.json")
    rows = {x["index"]: x for x in bank["forms"]}
    cat = {x["index"]: x for x in check("catalogue.json")["forms"]}
    inner = check("results.json")["arms"]["inner"]["rows"]
    forecasts = check("short.json")["rows"]["inner"]
    roots = check("fourths.json")["rows"]["inner"]
    working = {x["index"]: (p, q) for x,p,q in zip(inner,forecasts,roots,strict=True)}
    chosen = dict(zero=max(rows,key=lambda i: discrepancy(rows[i])[0]),
                  ratio=max(rows,key=lambda i: discrepancy(rows[i])[1]),
                  fourth=max(inner,key=lambda t: t["fourth"][1])["index"],
                  gas=max(inner,key=lambda t: t["gas"])["index"])
    ids = sorted(set(chosen.values()),reverse=not args.write)
    print(chosen, flush=True)
    version = subprocess.run([args.gp,"--version"],text=True,capture_output=True,check=True)
    require((version.stdout+version.stderr).strip().splitlines()[0].strip() == bank["version"],
            "GP version drift")
    with patch.object(gp, "RULES", (RULE,)), ThreadPoolExecutor(max_workers=args.workers) as pool:
        fresh = list(pool.map(partial(gp.integrate,args.gp), [cat[i] for i in ids]))
    details = []
    for trial in sorted(fresh, key=lambda q: q["index"]):
        i = trial["index"]
        combined = {k: [rows[i][k][1],trial[k][0]] for k in ("searches","ratios")}
        delta_zero, delta_ratio = discrepancy(combined)
        p,q = working[i]
        z = list(map(D,trial["searches"][0]["zeros"]))
        require(signature_ok(z,4), "Short reference")
        details.append(dict(index=i, fresh=trial, zero_change=delta_zero, gas_change=delta_ratio,
                            fourth=float(abs(D(str(q["roots"][3]))-z[3])),
                            gas=max(errors(p["ratios"],numbers(trial["ratios"][0])))))
    maxima = {k: max(t[k] for t in details) for k in ("zero_change","gas_change","fourth","gas")}
    print(maxima)
    finish("mesh.json",src,args.write,chosen=chosen,rows=details,maxima=maxima,version=bank["version"],
           scope="Post hoc sensitivity. Only extrema of the two meshes and of the inner reader.")


if __name__ == "__main__":
    run(options(__doc__))
