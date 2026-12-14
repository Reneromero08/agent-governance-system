"""Project anonymous Maass log magnitudes with and without local overtones.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh peel227.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
import argparse
from hashlib import sha256
import json
from math import log
from pathlib import Path
import subprocess
import numpy as np

from shared_log import P, A
from filter224 import sample_weights, SIGMA, ERROR
from harmonic224 import correction

HERE = Path(__file__).resolve().parent
DESIGN = ("PEEL_PLAN227.md", "peel227.py", "shared_log.py", "filter224.py", "harmonic224.py")
PACKETS = tuple("wave227_" + str(i) + ".txt" for i in range(7))
SCALE = 10**14
ARMS = ("raw", "only128", "only125", "full")
LABELS = ("clean", "plus", "minus", "prefix")


def need(condition, message):
    if not condition:
        raise ValueError(message)


def digest(raw):
    return sha256(raw).hexdigest()


def encoded(data):
    return (json.dumps(data, indent=2, sort_keys=True, allow_nan=False)+"\n").encode("ascii")


def lock(name):
    raw = (HERE/name).read_bytes()
    need(raw==subprocess.check_output(["git", "show", "HEAD:./"+name], cwd=HERE),
         "Uncommitted input "+name)
    return raw


def save(name, data, write):
    path = HERE/name
    if write:
        with path.open("xb") as f:
            f.write(data)
    need(path.read_bytes()==data, "Replay mismatch for "+name)


def mode():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true")
    group.add_argument("--check", action="store_true")
    return parser.parse_args().write


def grid(m):
    w,t = sample_weights(6,m)
    cosines = np.cos(np.outer(np.log(P), t))
    matrix = 2*(np.array(P)**SIGMA)[:,None]*cosines*w
    return t, matrix, np.sign(cosines[P.index(127)])


def overtones(t, raw):
    # |a| <= 2.5 implies both roots have modulus <= 2, below 2^1.4.
    need(np.all(np.isfinite(raw)) and max(abs(raw[:4]))<=2.5,"Unstable local roots")
    result = np.zeros_like(t)
    for q,x in zip(P[:4],raw[:4],strict=True):
        z = np.exp((-SIGMA-1j*t)*log(q))
        result -= np.log(np.abs(1-x*z+z*z)) + x*z.real
    return result


def predict(y, design, bias=0):
    t,matrix,sign = design
    need(y.shape==t.shape and np.all(np.isfinite(y)),"Invalid log measurements")
    v = y-np.log1p(bias*sign)
    raw = matrix@v
    full = matrix@(v-overtones(t,raw))
    def single(q,k):
        length = (len(t)-1)//3+1
        return raw-np.array([correction(length,6,p,q,k,raw[P.index(q)]) for p in P])
    outputs = (raw,single(2,7),single(5,3),full)
    result = {}
    for key,x in zip(ARMS,outputs,strict=True):
        x[:4] = raw[:4]
        need(np.all(np.isfinite(x)), "Invalid prediction")
        result[key] = [format(v,".12f") for v in x]
    return result


def run(write):
    sources = {f:digest(lock(f)) for f in DESIGN}
    full,short = grid(80),grid(20)
    rows = {}
    for name in PACKETS:
        raw = (HERE/name).read_bytes()
        sources[name] = digest(raw)
        logs = np.array([int(x)/SCALE for x in raw.splitlines()])
        rows[name] = dict(clean=predict(logs,full), plus=predict(logs,full,ERROR),
                          minus=predict(logs,full,-ERROR),
                          prefix=predict(logs[:len(short[0])],short))
    need(len(set(sources[n] for n in PACKETS))==7, "Repeated packet")
    out = encoded(dict(sources=sources,primes=P,rows=rows))
    save("peel227.json",out,write)
    print("Predicted",len(rows),"anonymous packets",digest(out))


if __name__=="__main__":
    run(mode())
