"""Fit the writer using only the anonymous center table.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from fractions import Fraction as F
from math import comb, isqrt
import numpy as np
from ledger22 import S, E, read, pin, save, need

Q = 1 << 56
TOL = F(1,8192)
MENU = "d6ce19c0953929cf6a54d617821126316c6b7a6e21875e3bfb81d1574fbea6ad"


def width(states):
    return (states-1).bit_length()


def rates(n,k):
    d = n-1
    # At least (2/epsilon)^d / binomial(2d,d) messages, rounded upward.
    div = comb(2*d,d)
    lower = ((2*8192)**d+div-1)//div
    return dict(lower_bits=width(lower), bits=width(comb(k+d,d)), plain=d*width(k+1))


def fit(block):
    n = len(block[0])
    cols = np.array([[S]+[v for site in block for v in site[i]]
                     for i in range(n)], dtype=object)
    sol,_,rank,_ = np.linalg.lstsq(cols.astype(float)/S, np.eye(n), rcond=None)
    need(rank==n,"calibration rank")
    W = np.array([[int(round(float(x)*Q)) for x in row] for row in sol.T], object)
    W[-1] = -W[:-1].sum(axis=0)
    W[-1,0] += Q
    scale = Q*S
    resid = max(abs(W@cols.T-scale*np.eye(n,dtype=object)).sum(axis=0))
    radii = []
    for site in block:
        peak = max(S,max(abs(x)+abs(y)+2 for x,y in site))
        radii.extend([1+(peak+E-1)//E]*2)
    A = W[:,1:]*np.array(radii,object)
    box = abs(A).sum()
    # ||A z||_1^2 <= m max_sign sign' A A' sign for ||z||_inf <= 1
    square = len(radii)*abs(A@A.T).sum()
    gram = isqrt(square) + int(isqrt(square)**2 != square)
    bound = F(resid+min(box,gram),scale)
    k = int(F(n,2)/(TOL-bound))+1 if bound<TOL else 1<<21
    total = bound+F(n,2*k)
    peak = np.array([S]+[max(abs(v) for v in r)+e
                          for r,e in zip(cols.T[1:],radii,strict=True)],object)
    result = dict(n=n, k=k, rows=W[:-1].tolist(), fit=resid, box=box, gram=gram,
                  bound=str(bound), error=str(total), certified=total<TOL,
                  accumulator_bits=max(abs(W)@peak).bit_length()+1,
                  weight_bits=max(abs(W).flat).bit_length()+1, **rates(n,k))
    print(n, "joint",float(bound),"K",k, "total",float(total),
          "bits",result["lower_bits"],result["bits"],result["plain"])
    return result


def estimate(samples, plan):
    # Exactly two weighted adds per stored row and site, biases once.
    work = [row[0]*S for row in plan["rows"]]
    for j,(x,y) in enumerate(samples):
        for i,row in enumerate(plan["rows"]):
            work[i] += x*row[2*j+1] + y*row[2*j+2]
    need(j==79, "sites")
    work.append(Q*S-sum(work))
    return [max(0,u) for u in work]


def encode(weights, k):
    total = sum(weights)
    v,rem = map(list,zip(*(divmod(x*k,total) for x in weights)))
    extra = k-sum(v)
    need(0<=extra<len(v),"remainders")
    for i in sorted(range(len(rem)),key=lambda i:-rem[i])[:extra]:
        v[i] += 1
    # Stars and bars in colexicographic order. The last cell is implicit.
    rank = 0
    used = 0
    for i,x in enumerate(v[:-1]):
        used += x
        rank += comb(used+i,i+1)
    return rank


if __name__=="__main__":
    need(pin("../entropy/menu.json")==MENU,"menu")
    save("design",dict(menu=MENU, writer=pin("writer.py"),
                       panels=[fit(b) for b in read("../entropy/menu")]))
