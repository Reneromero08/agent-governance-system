"""Post-test diagnostic. Compare complex errors to the omitted n=1 tail.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash inspect.sh
"""
import json
import sys

import numpy as np

from heat import HERE, encode, stream, check
from observer import prep, FREQ
from verify import arithmetic


def diagnose():
    data = json.loads((HERE/"observations.json").read_text())
    grades = json.loads((HERE/"results.json").read_text())["grades"]
    # Interior ends at k=40. The prediction uses only the known normalization.
    x = np.arange(41, 81)*np.log(2)/8
    e = np.exp(-np.exp(x)/2)
    tail = np.exp(1j*np.outer(FREQ, x)) @ (np.exp(.5*x)*(e-3*e**2+2*e**4))
    response = []
    for (label, obs), g in zip(data["cases"], grades, strict=True):
        if not g["relation"]:
            continue
        d, f, u, v = label
        _, coeff = arithmetic(d, f, u)
        poly = sum(w*np.exp(-(.5+1j*FREQ)*np.log(n)) for n, w in coeff.items())
        predicted = (poly-1)*tail
        def residual(dtype):
            def spectrum(k, m):
                y = np.asarray(stream(d, k, m), dtype=dtype)
                return prep(y, data["rule"])["spectrum"]
            return spectrum(f, v)-poly*spectrum(1, u)

        exact_grid, coarse_grid = residual(float), residual(np.float32)
        norm = np.linalg.norm
        mismatch = float(norm(exact_grid-predicted)/norm(predicted))
        rounding = float(norm(coarse_grid-exact_grid)/norm(predicted))
        response.append(dict(case=label, edge_norm=float(norm(predicted)),
            unaccounted_fraction=mismatch, rounding_ratio=rounding,
            accepted32=obs["rounded"]["op"]["admitted"]))
    return dict(first_missing=float(np.exp(x[0])/2), samples=response)


if __name__ == "__main__":
    out = HERE/"edge.json"
    evidence = diagnose()
    if sys.argv[1:] == ["--record"]:
        with out.open("x") as fp:
            fp.write(encode(evidence)+"\n")
    elif sys.argv[1:] != ["--check"] or out.read_text().strip() != encode(evidence):
        raise ValueError("edge diagnostic drift")
    rows = evidence["samples"]
    print("max unexplained fraction", max(r["unaccounted_fraction"] for r in rows))
    for flag in (False, True):
        ratios = [r["rounding_ratio"] for r in rows if r["accepted32"] == flag]
        if ratios:
            print("FP32 admitted", flag, len(ratios), min(ratios), max(ratios))
