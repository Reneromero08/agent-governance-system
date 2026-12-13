"""Recheck mesh extrema, every mesh fault, primary extrema and every retry at 256 bits.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B mesh200.py --gp "$PARI_GP" --check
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

from band200 import check, finish, options, pins, require
import gas_reference196 as gp
from mesh198 import RULE, discrepancy
from score198 import errors, numbers, signature_ok


def select(rows, result):
    valid = [t for t in result["arms"]["adaptive"]["rows"] if not t["abstained"]]
    complete = [t for t in valid if t["fourth"] and t["fourth"][1] is not None]
    changes = {i: discrepancy(t) for i, t in rows.items()}
    return dict(zero=[max(rows, key=lambda i: changes[i][0])],
                ratio=[max(rows, key=lambda i: changes[i][1])],
                fourth=[max(complete, key=lambda t: t["fourth"][1])["index"]] if complete else [],
                gas=[max(valid, key=lambda t: t["gas"][1])["index"]] if valid else [],
                failed=[i for i, (z, g) in changes.items() if z > 1e-6 or g > 1e-7],
                retry=result["retried"])


def run(args):
    src = pins("mesh200.py", "mesh198.py", "score200.py", "gas_reference196.py", "score198.py",
               "gas196.py", *gp.LINKS, "direct.json", "catalogue.json", "results.json",
               "predictions.json", "fourths.json")
    bank = check("direct.json")
    rows = {x["index"]: x for x in bank["forms"]}
    cat = {x["index"]: x for x in check("catalogue.json")["forms"]}
    result = check("results.json")
    idx = {t["index"]: j for j, t in enumerate(result["arms"]["adaptive"]["rows"])}
    forecasts = check("predictions.json")["rows"]
    roots = check("fourths.json")["rows"]
    chosen = select(rows, result)
    ids = sorted(set().union(*chosen.values()), reverse=not args.write)
    print(chosen, flush=True)
    version = subprocess.run([args.gp, "--version"], text=True, capture_output=True, check=True)
    require((version.stdout+version.stderr).strip().splitlines()[0].strip() == bank["version"], "Version")
    with patch.object(gp, "RULES", (RULE,)), ThreadPoolExecutor(max_workers=args.workers) as pool:
        fresh = list(pool.map(partial(gp.integrate, args.gp), [cat[i] for i in ids]))
    details = []
    for trial in sorted(fresh, key=lambda q: q["index"]):
        i = trial["index"]
        combined = {k: [rows[i][k][1], trial[k][0]] for k in ("searches","ratios")}
        zero, gas = discrepancy(combined)
        z = list(map(D, trial["searches"][0]["zeros"]))
        require(signature_ok(z, 4), "Short reference")
        tests = {}
        for k in forecasts:
            p, q = forecasts[k][idx[i]], roots[k][idx[i]]
            tests[k] = dict(
                fourth=float(abs(D(str(q["roots"][3]))-z[3])) if signature_ok(q["roots"],4) else None,
                gas=None if p["abstained"] else max(errors(p["ratios"], numbers(trial["ratios"][0]))))
        details.append(dict(index=i, fresh=trial, zero_change=zero, gas_change=gas, tests=tests))
    maxima = {k: max(t[k] for t in details) for k in ("zero_change","gas_change")}
    print(maxima)
    finish("mesh.json", src, args.write, chosen=chosen, rows=details, maxima=maxima, version=bank["version"],
           scope="Supplement only. No replacement of frozen reference checks.")


if __name__ == "__main__":
    run(options(__doc__))
