"""Select reflected sites and certify the entire inverse before any signal.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from pathlib import Path
from math import isqrt
from hashlib import sha256
import json
import sys
import numpy as np
from flint import arb as R, acb as C, arb_mat, ctx

ctx.prec, ctx.threads = 208, 1
HERE = Path(__file__).resolve().parent
D, A = 65536, 127
S = R(57)/2
EPS = R(2)**-32
STEP, OUT = 2**48, 2**44
PI = R.pi()
TAIL = R(2)**(1-S)*(1+2/(S-2))
MAX = (R(D+A)/D)**28
ERR = MAX*TAIL + EPS*MAX*(1+TAIL)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def save(name, data):
    text = json.dumps(data, separators=(",",":"), sort_keys=True, allow_nan=False)+"\n"
    path = HERE/(name+".json")
    if sys.argv[1:] == ["--record"]:
        with path.open("x") as f:
            f.write(text)
    elif sys.argv[1:] != ["--check"] or path.read_text() != text:
        raise ValueError("receipt mismatch "+name)


def load(name):
    return json.loads((HERE/(name+".json")).read_text())


def fundamental(d):
    if d%4 != 3 and d%16 not in (4,8):
        return False
    n = d if d%4 else d//4
    return all(n%(k*k) for k in range(2,isqrt(n)+1))


def site(j):
    return C(S, 2*PI*D*j/(2*A+1))


def correction(s):
    # Principal log-gamma factors are used only under an exponential.
    return ((s-R(1)/2)*(4*PI*PI/D).log()+(1-s).lgamma()-s.lgamma()).exp()


def roof(x, scale=10**15):
    return int((x.upper()*scale).upper().ceil().unique_fmpz())


def table(fields):
    rows = []
    for j in range(A+1):
        s = site(j)
        require(abs(correction(s)) < 1, "normalization")
        z = [((s-R(1)/2)*(R(d)/D).log()).exp() for d in fields]
        rows.extend([[v.real for v in z], [v.imag for v in z]])
    return rows


def pivot_order(mat):
    # Take the row that best sees a still-unseen combination of fields.
    # Consume the whole complex reading (at most two directions) each time.
    residual = mat.copy()
    seen = []
    while len(seen) <= A:
        power = (residual*residual).sum(axis=1)
        if seen and max(power) < 1e-18:
            break
        j = int(np.argmax(power))//2 if seen else 0
        if j in seen:
            raise ValueError("pivot loop")
        seen.append(j)
        for k in sorted((2*j,2*j+1),key=lambda k:-power[k]):
            v = residual[k].copy()
            if np.linalg.norm(v) > 1e-10:
                v /= np.linalg.norm(v)
                residual -= (residual@v)[:,None]*v
        residual[[2*j,2*j+1]] = 0
    return seen+[j for j in range(A+1) if j not in seen]


def indices(sites):
    return [i for j in sites for i in (2*j,2*j+1)]


def certify(rows, real, sites):
    idx = indices(sites)
    mat = real[idx]
    rank = int(np.linalg.matrix_rank(mat))
    info = dict(reads=len(sites), rank=rank, ok=False)
    if rank != mat.shape[1]:
        return info, None
    inv = np.linalg.pinv(mat)
    # Convert the proposal to exact dyadics, then recompute all errors in Arb.
    words = [[round(float(x)*STEP) for x in line] for line in inv]
    exact = arb_mat([[R(w)/STEP for w in line] for line in words])
    product = exact * arb_mat([rows[i] for i in idx])
    gains, residuals, bounds = [], [], []
    for k,line in enumerate(words):
        gain = R(sum(map(abs,line)))/STEP
        residual = max(abs(product[k,l]-int(k==l)).upper() for l in range(len(words)))
        err = residual + gain*ERR + R(1)/OUT
        gains.append(roof(gain,10**6))
        residuals.append(roof(residual))
        bounds.append(roof(err))
    info.update(gain_millionths=max(gains), residual_e15=max(residuals),
                bound_e15=max(bounds),ok=max(bounds)<=10**9)
    return info, words


def plan():
    fields = [d for d in range(D-A,D+A+1) if fundamental(d)]
    rows = table(fields)
    mat = np.array(rows,dtype=float)
    order = pivot_order(mat)
    path = []
    for n in range(1,A+2):
        info, weights = certify(rows,mat,order[:n])
        path.append(info)
        if info["ok"]:
            break
    require(info["ok"],"no certified design")
    sites = order[:n]
    simple = [round(j*A/(n-1)) for j in range(n)]
    base,_ = certify(rows, mat, simple)
    full,_ = certify(rows, mat, list(range(A+1)))
    return dict(fields=fields, sites=sites, path=path, baseline=base,
                simple_sites=simple, full=full, noise_e15=roof(ERR),
                tail_e15=roof(TAIL), height_ceiling=roof(site(max(sites)).imag,1)), weights


if __name__ == "__main__":
    report, weights = plan()
    save("schedule",report)
    save("inverse",weights)
    print(len(report["fields"]), report["path"][-1],report["baseline"],report["full"])
    print(report["sites"],sha256((HERE/"inverse.json").read_bytes()).hexdigest()[:16])
