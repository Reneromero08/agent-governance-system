"""Summarize the frozen comparison and bootstrap whole streams.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_consult.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 decide when another observer can improve an inquiry
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite simulated observers with anonymous sign panels
"""
import numpy as np

from orders import RATES
from panels import HOME, TEST, check, digest, encode, seal, source_hashes
from policy import FEES, FIRST, WIDTHS
from score import METHODS, load

SEED = 5900000000
PRIMARY = FEES.index(8)


def describe(x, count, fee):
    asked, gross = x.sum(axis=0).T
    return {name: dict(requests=int(a), units=int(g), gross=float(g/(count*32)),
                       ask=float(a/count), net=float((8*g-fee*a)/(count*256)))
            for name, a, g in zip(METHODS, asked, gross, strict=True)}


def estimates(x, count):
    rng = np.random.default_rng(SEED)
    scores = (8*x[..., 1] - np.asarray(FEES)*x[..., 0])
    differences = scores[:, :1]-scores[:, 1:]
    draws = []
    for _ in range(100):
        idx = rng.integers(len(TEST), size=(100, len(TEST)))
        draws.append(differences[idx].sum(axis=1))
    draws = np.concatenate(draws)/(256*count)
    ci = np.quantile(draws, [0.025, 0.975], axis=0)
    result = {}
    for f, fee in enumerate(FEES):
        bounds = {m: dict(mean=float(differences[:, i, f].sum()/(count*256)),
                          interval=ci[:, i, f].tolist())
                  for i, m in enumerate(METHODS[1:])}
        result[str(fee)] = dict(stats=describe(x[:, :, f], count, fee), versus=bounds)
    return result


def report(write=False):
    data = load()
    total = len(TEST)*32*40
    fees = estimates(data.sum(axis=(1, 2, 3)), total)
    row = fees["8"]["versus"]
    primary = all(row[m]["interval"][0] > 0 for m in ("never", "always"))
    geometry = primary and all(row[m]["interval"][0] > 0 for m in ("width", "balance", "pooled"))
    groups = {}
    for axis, labels, name in ((1, FIRST, "first"), (2, WIDTHS, "middle"), (3, RATES, "errors_4")):
        groups[name] = {str(k): describe(np.take(data, i, axis=axis).sum(axis=(1, 2))[:, :, PRIMARY],
                                         total//len(labels), 8)
                        for i, k in enumerate(labels)}
    full = data[:, 1, 4, :, :, PRIMARY]
    groups["both_16"] = describe(full.sum(axis=1), total//10, 8)
    groups["both_16_clean"] = describe(full[:, 0], total//40, 8)
    for key, v in row.items():
        scores = fees["8"]["stats"]
        check(abs(scores["compass"]["net"]-scores[key]["net"]-v["mean"]) < 1e-12, "Bad weight")
    record = dict(hashes=source_hashes(HOME, ["scores.json", "summary.py"]), primary=primary,
                  geometry=geometry, trials=total, base_cases=len(TEST)*32, seed=SEED, fees_256=fees,
                  primary_breakdown=groups, bootstrap=10000, streams=len(TEST))
    seal("results.json", encode(record), write)
    print("Primary", primary, "geometry", geometry, digest("results.json"), flush=True)
    return record
