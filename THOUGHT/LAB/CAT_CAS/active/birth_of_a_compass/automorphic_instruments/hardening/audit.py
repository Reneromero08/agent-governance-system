"""Run the registered fresh-state cohort, nulls and numerical checks.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 fresh Maass state identification and numerical error audit
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical comparison on a finite set of published odd Maass forms
"""
import argparse
import json

import numpy as np

from capture import HERE, PANEL
from collocation import reconstruct
from enclosures import certify_brackets
from instruments import prime_view
from strict_match import root_scan, score, series_task

from apparatus import U, borrow
from inputs import DATA, encode, hash_bytes, require
from run import RESULT, observations
from followup import EXTENSION, PRIMARY

REPORT = HERE/"audit.json"
PROTOCOL = "3430ee79e4817101612d1c967500061e399fe77f6839d44e82ed7ed388f1268d"
FIXTURE = "77e3e5ddcbb231680ad3a16d34891252e937d7ff437b352ccd15f889ee91912a"
ORIGINAL_REFLECTION = "26c27068966d7cf71df2921176757a02fc52a86a69c3a2a7e34f23db0292efcf"
PRIME_BUDGETS = (1,3,5,8,15)
NOISE = (1e-6,1e-4,1e-3)


def run_scans(task):
    main = root_scan(task)
    dense = root_scan(task,spacing=1/32,start=.001)
    offset = root_scan(task,spacing=1/32,start=.001,offset=1/64)
    return main, dict(dense=dense, offset=offset, early=[z for z in dense if z < .125],
                      early_offset=[z for z in offset if z < .125],
                      changed=(len(main) != len(dense) or len(dense) != len(offset) or
                               any(abs(a-b)>1e-5 for a,b in zip(main,dense)) or
                               any(abs(a-b)>1e-5 for a,b in zip(dense,offset))))


def compare(wave, prime):
    return dict(first_three=score([w[:3] for w in wave],[p[:3] for p in prime],3),
                fourth=score([w[3:4] for w in wave],[p[3:4] for p in prime],1))


def work_wave(spectral_inputs):
    # These are only local spectral parameters used by the numerical
    # acquisition. No catalogued coefficients or generation IDs enter.
    rng = np.random.default_rng(np.random.SeedSequence(48082).spawn(2)[0])
    order = rng.permutation(len(spectral_inputs)).tolist()
    cases = []
    for i in order:
        r = spectral_inputs[i]
        signal, diagnostics = reconstruct(r,U)
        fine, fine_diagnostics = reconstruct(r,U,terms=30,quadrature=384)
        scale = (-1 if rng.integers(2) else 1)*rng.uniform(.5,2.)
        borrowed, receipt = borrow(signal*scale,rng)
        roots, check = run_scans(series_task(U,borrowed))
        cases.append(dict(roots=roots, scans=check, solve=diagnostics,
                          fine_solve=fine_diagnostics,
                          fine_roots=root_scan(series_task(U,fine)),
                          profile_error=float(np.max(abs(signal-fine))),
                          receipt=receipt, samples=borrowed))
    return order,cases


def work_prime(primes, input_weights):
    rng = np.random.default_rng(np.random.SeedSequence(48082).spawn(2)[1])
    order = rng.permutation(len(input_weights)).tolist()
    cases = []
    for i in order:
        packet, receipt = borrow(np.column_stack((primes,input_weights[i])),rng)
        p,a = packet[:,0].astype(int),packet[:,1]
        counts = {}
        for n in PRIME_BUDGETS:
            task, fit = prime_view(p[:n],a[:n])
            if n == max(PRIME_BUDGETS):
                roots, scans = run_scans(task)
            else:
                roots = root_scan(task)
            counts[n] = dict(roots=roots, fit=fit)
        cases.append(dict(budgets=counts, scans=scans, receipt=receipt))
    return order,cases


def local_linear(reference, radii):
    # For each query use only the other thirteen labels and fingerprints.
    # At either endpoint use the two nearest anchors for extrapolation.
    result = []
    for j,r in enumerate(radii):
        grid = [k for k in np.argsort(radii) if k != j and len(reference[k]) == 4]
        lower = sum(radii[k] < r for k in grid)
        cut = min(max(1,lower),len(grid)-1)
        a,b = grid[cut-1:cut+1]
        f = (r-radii[a])/(radii[b]-radii[a])
        result.append(np.round(np.array(reference[a]) +
                     f*(np.array(reference[b])-reference[a]),9).tolist())
    return result


def fresh(data):
    states = data["forms"]
    primes = data["primes"]
    radii = [d["r"] for d in states]
    weights = [[d["coefficients"][p-1] for p in primes] for d in states]
    order_a, cases_a = work_wave(radii)
    order_b, cases_b = work_prime(primes,weights)
    # Every production fit is now frozen. Labels are used only below.
    waves = [cases_a[order_a.index(j)] for j in range(len(states))]
    prime = [cases_b[order_b.index(j)] for j in range(len(states))]
    matches = {}
    ref = [v["roots"] for v in waves]
    for n in PRIME_BUDGETS:
        matches[f"primes_{n}"] = compare(ref,[v["budgets"][n]["roots"] for v in prime])
    matches["fine_wave_solver"] = compare([v["fine_roots"] for v in waves],
                                          [v["budgets"][15]["roots"] for v in prime])
    match = [v["budgets"][15]["roots"] for v in prime]
    unweighted = [root_scan(prime_view((),(),r=r)[0]) for r in radii]
    matches["spectral_only"] = compare(ref,unweighted)
    matches["spectral_interpolator"] = compare(ref,local_linear(ref,radii))
    swapped = []
    donor = []
    for j,r in enumerate(radii):
        k = min((k for k in range(len(states)) if k != j),key=lambda k: abs(r-radii[k]))
        donor.append(k)
        swapped.append(root_scan(prime_view(primes,weights[k],r=r)[0]))
    matches["same_r_swapped_weights"] = compare(ref,swapped)
    nearest_delta = min((abs(radii[j]-radii[k]), j,k) for j,k in enumerate(donor))
    control_rng = np.random.default_rng(48083)
    for magnitude in NOISE:
        predictions = []
        for view in waves:
            s = view["samples"]
            v = s+control_rng.standard_normal(len(s))*magnitude*np.max(abs(s))
            predictions.append(root_scan(series_task(U,v)))
        matches[f"wave_noise_{magnitude:g}"] = compare(predictions,match)
    valid_waves = 0
    for j,v in enumerate(waves):
        v["intervals"] = certify_brackets(U,v.pop("samples"),v["roots"])
        v["coefficient_error"] = max(abs(a-b) for a,b in
                                     zip(v["solve"]["first8"],states[j]["coefficients"][:8],strict=True))
        v["within_checks"] = (v["coefficient_error"] < 2e-5 and
                              v["solve"]["heldout_error"] < 1e-7 and v["profile_error"] < 1e-7)
        valid_waves += v["within_checks"]
    _, j,k = nearest_delta
    closest = dict(pair=[states[j]["index"],states[k]["index"]],r_gap=round(nearest_delta[0],9),
                   swapped=[matches["same_r_swapped_weights"]["first_three"]["distances"][t][t]
                            for t in [j,k]])
    return dict(n=len(states), ids=[x["index"] for x in states],
                receipts=dict(wave_order=order_a,prime_order=order_b), wave=waves, prime=prime,
                matches=matches,wave_checks=valid_waves,nearest_spectral_swap=closest,
                swapped_donors=[states[k]["index"] for k in donor])


def original():
    require(hash_bytes(RESULT.read_bytes()) == PRIMARY, "Original result changed")
    require(hash_bytes(EXTENSION.read_bytes()) == ORIGINAL_REFLECTION, "Original follow-up changed")
    report = json.loads(RESULT.read_bytes())
    rows = json.loads(DATA.read_bytes())
    extended = json.loads(EXTENSION.read_bytes())
    waves, filtered, order_a, order_b, receipts = observations(rows["forms"],rows["primes"])
    require(receipts == report["acquisitions"]["receipts"], "Original observation drift")
    all_intervals, grids, prime_grids = [], [], []
    for j in range(len(order_a)):
        a = waves[order_a.index(j)]
        p, c = filtered[order_b.index(j)]
        rho = extended["prime_fits"]["15"][j]["fitted_r"]
        _, wave_check = run_scans(series_task(U,a))
        _, prime_check = run_scans(prime_view(p,c,r=rho)[0])
        checks = certify_brackets(U,a,extended["wave"][j])
        all_intervals.extend(dict(state=rows["forms"][j]["index"],ordinal=i,**check)
                             for i,check in enumerate(checks,start=1))
        grids.append(wave_check)
        prime_grids.append(prime_check)
    direct = compare(extended["wave"],[row["roots"] for row in extended["prime_fits"]["15"]])
    require(direct["first_three"]["true"] == 7 and direct["first_three"]["false"] == 0,
            "Reported original reflection decisions changed")
    require(direct["fourth"]["true"] == 7 and direct["fourth"]["false"] == 0,
            "Reported original fourth-root decisions changed")
    primal = score(report["wave"],[f["roots"] for f in report["prime"]],3)
    require(primal["true"] == 5 and primal["false"] == 0, "Primary census changed")
    return dict(intervals=all_intervals, wave_grid=grids, prime_grid=prime_grids,
                strict_primary=primal, strict_reflection=direct)


def sources():
    names = ("PROTOCOL.md","panel.json","capture.py","collocation.py","instruments.py",
             "strict_match.py","enclosures.py","audit.py",
             "../apparatus.py","../reflection.py","../prime_observer.py","../results.json",
             "../extension.json","../inputs.py","../inputs.json","../run.py","../followup.py",
             "../roots.py","../wave_observer.py")
    return {n: hash_bytes((HERE/n).read_bytes()) for n in names}


def replay(write=False):
    custody = sources()
    require(custody["PROTOCOL.md"]==PROTOCOL and custody["panel.json"]==FIXTURE,"Holdout inputs drifted")
    report = dict(fresh=fresh(json.loads(PANEL.read_bytes())),original=original(),sources=custody)
    require(custody==sources(),"Inputs changed")
    raw = encode(report)
    if write:
        REPORT.write_bytes(raw)
    require(REPORT.read_bytes()==raw,"Hardened replay differs")
    panel = report["fresh"]
    for method,result in panel["matches"].items():
        print(method,{k:(v["true"],v["false"],v["nearest"]) for k,v in result.items()},flush=True)
    print("Original interval certifications",sum(c["valid"] for c in report["original"]["intervals"]))
    print("Original predictions inside brackets",
          sum(c["valid"] and c["contains_reported"] for c in report["original"]["intervals"]))
    print("Fresh interval certifications",sum(c["valid"] for v in panel["wave"] for c in v["intervals"]))
    print("Wave solve checks",panel["wave_checks"])
    print("Closest spectral swap",panel["nearest_spectral_swap"])
    print("Replay SHA-256",hash_bytes(raw),flush=True)
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--check",action="store_true")
    replay(parser.parse_args().write)
