"""Certify optimal recovery on the free cosine dictionary with interval arithmetic.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh minimax254.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

import json
from pathlib import Path
from flint import arb,arb_mat,ctx
from design254 import free,ratios,TARGETS,N
from peel227 import need,digest,encoded,mode,save,lock
from transfer252 import angle

SCALE = 10**15


def ball(x):
    return arb(x.numerator)/x.denominator


def bounds(x):
    return [int((x*SCALE).lower().floor().unique_fmpz()),
            int((x*SCALE).upper().ceil().unique_fmpz())]


def dictionary():
    # Represent every decimal norm ratio as an exact fraction, then
    # enclose the real cosines. No floating LP matrix is trusted.
    f = {x:ball(x).log()/4 for x in ratios()}
    return {x:[(j*w).cos() for j in range(N)] for x,w in f.items()}


def analyze(p,columns,active):
    keys = free(p)
    j = keys.index(p)
    C = arb_mat([columns[t] for t in keys]).transpose()
    L = list(active)
    history = []
    need(len(L)==len(keys) and len(set(L))==len(L) and min(L)>=0 and max(L)<N,"Basis")
    for _ in range(60):
        B = arb_mat([[C[k,t] for t in range(len(L))] for k in L])
        inv = B.inv()
        w = [inv[j,i] for i in range(len(L))]
        need(all(abs(u)>0 for u in w),"Degenerate row")
        sign = [1 if u>0 else -1 for u in w]
        v = inv*arb_mat([[i] for i in sign])
        responses = C*v
        gain = sum(map(abs,w))
        need(gain.overlaps(v[j,0]),"Primal/dual mismatch")
        # On active rows equality holds by construction. Check EVERY
        # other row strictly. A wide interval may not count as feasible.
        used = set(L)
        others = [i for i in range(N) if i not in used]
        worst = max(others,key=lambda i:float(abs(responses[i,0])))
        if all(abs(responses[i,0])<1 for i in others):
            break
        # Exchange one active constraint if a float proposal was inaccurate.
        r = responses[worst,0]
        need(abs(r)>1,"Insufficient precision in exchange")
        coeff = arb_mat([[C[worst,t] for t in range(len(L))]])*inv
        sigma = 1 if r>0 else -1
        ratios_out = [(float(w[k]/(sigma*coeff[0,k])),k) for k in range(len(L))
                      if w[k]*sigma*coeff[0,k]>0]
        _,drop = min(ratios_out)
        history.append([L[drop],worst])
        L[drop] = worst
    else:
        raise ArithmeticError("Exchange limit")
    d = abs(ball(angle(TARGETS[p],64)[0]))
    eps = arb(95)/10**7
    # Equal shifts in both oriented weights preserve the target contrast.
    risk = eps*p*p*gain/(2*d)
    limit = arb(3)/100
    b = next(i for i in range(64) if risk/2**i < limit)
    need(b==0 or risk/2**(b-1)>limit,"Unresolved price")
    # Expose how far the free adversary travels outside natural ranges.
    amplitude = max((abs(v[i,0])*eps*ball(k)**2/2**max(0,b-1),i)
                    for i,k in enumerate(keys) if k!=1 and k!=p)
    return dict(active=L,signs=sign,swaps=history,gain=bounds(gain),
                nonbasic_worst=worst,nonbasic_response=bounds(abs(responses[worst,0])),
                risk=bounds(risk),depth=b,critical_nuisance=str(keys[amplitude[1]]),
                nuisance_shift=bounds(amplitude[0]))


def replay():
    ctx.prec,ctx.threads = 192,1
    design = json.loads(lock("design254.json"))
    need(design["ratios"]==list(map(str,ratios())),"Support mismatch")
    for k,h in design["inputs"].items():
        need(digest(lock(k))==h,"Design source")
    columns = dictionary()
    out = {}
    for p in TARGETS:
        v = analyze(p,columns,design["active"][str(p)])
        print(p,len(v["swaps"]),v["gain"][0]/SCALE,v["risk"][0]/SCALE,
              v["depth"],v["critical_nuisance"],v["nuisance_shift"][0]/SCALE,flush=True)
        out[str(p)] = v
    return out


if __name__=="__main__":
    writing = mode()
    records = replay()
    pins = {k:digest(lock(k)) for k in ("design254.py","design254.json","transfer252.py")}
    pins["minimax254.py"] = digest(Path(__file__).read_bytes())
    save("minimax254.json",encoded(dict(inputs=pins,rows=records,scale=SCALE)),writing)
