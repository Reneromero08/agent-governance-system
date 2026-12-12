"""Freeze the five-prime predictions and match only the first three ordinates.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B evaluate.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer of a five-prime fingerprint and external numerical zero comparison
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical comparison on a finite set of published odd Maass forms
"""
import argparse
import json
import sys

import numpy as np

from cohort import HERE, PREDICT, record
from apparatus import U, borrow
from inputs import hash_bytes, require

sys.path.insert(1, str(HERE.parent/"hardening"))
from collocation import reconstruct
from instruments import prime_view
from strict_match import root_scan, score, series_task

REPORT = HERE / "predictions.json"
SOURCE_NAMES = ("PROTOCOL.md","fixture.json","cohort.py","predict.py","../apparatus.py",
                "../inputs.py","../hardening/collocation.py","../hardening/instruments.py",
                "../hardening/strict_match.py","../reflection.py","../prime_observer.py")


def wave_readout(r, rng):
    signal, diagnostics = reconstruct(r,U)
    scale = (-1 if rng.integers(2) else 1)*rng.uniform(.5,2.)
    sample, receipt = borrow(scale*signal,rng)
    roots = root_scan(series_task(U,sample))
    return dict(first_three=roots[:3],fourth=roots[3] if len(roots)==4 else None,
                residual=diagnostics["heldout_error"],rank=diagnostics["rank"],receipt=receipt)


def prime_readout(primes, weights, rng):
    packet, receipt = borrow(np.column_stack((primes,weights)),rng)
    task, fit = prime_view(packet[:,0].astype(int),packet[:,1],maximum=42)
    roots = root_scan(task)
    return dict(first_three=roots[:3],fourth=roots[3] if len(roots)==4 else None,
                fit=fit,receipt=receipt)


def unique_pairs(distances, margin):
    accepted = [[v is not None and v <= margin for v in row] for row in distances]
    columns = list(zip(*accepted,strict=True))
    return [[i,j] for i,row in enumerate(accepted) if sum(row)==1
            for j,yes in enumerate(row) if yes and sum(columns[j])==1]


def predictions():
    hashes = {n:hash_bytes((HERE/n).read_bytes()) for n in SOURCE_NAMES}
    data = json.loads(PREDICT.read_bytes())
    rows = data["forms"]
    primes = data["primes"]
    require(primes == [2,3,5,7,11] and len(rows) == 22, "Invalid five-prime fixture")
    require(all(len(row["weights"]) == 5 for row in rows), "Unexpected prime packet")
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(538032).spawn(2)]
    order_a, order_b = [rng.permutation(len(rows)).tolist() for rng in streams]
    wave = [wave_readout(float(rows[i]["r"]),streams[0]) for i in order_a]
    prime = [prime_readout(primes,[float(a) for a in rows[i]["weights"]],streams[1])
             for i in order_b]
    # Reattach labels only after both sets of observations are sealed.
    a = [wave[order_a.index(i)] for i in range(len(rows))]
    b = [prime[order_b.index(i)] for i in range(len(rows))]
    census = score([v["first_three"] for v in a],[v["first_three"] for v in b],3)
    decisions = unique_pairs(census["distances"],30_000_000)
    labels = [r["index"] for r in rows]
    require(hashes == {n:hash_bytes((HERE/n).read_bytes()) for n in SOURCE_NAMES},
            "Prediction input changed during run")
    return dict(labels=labels,wave=a,prime=b,orders=[order_a,order_b],census=census,
                decisions=[[labels[i],labels[j]] for i,j in decisions],sources=hashes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    result = predictions()
    record(REPORT,result,args.write)
    print("Intended threshold matches",result["census"]["true"])
    print("Wrong threshold pairs",result["census"]["false"])
    print("Correct uniquely identified",sum(a==b for a,b in result["decisions"]))
