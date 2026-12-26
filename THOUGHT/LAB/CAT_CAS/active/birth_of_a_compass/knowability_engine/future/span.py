"""Quantify which later questions force full continuous dimension.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from fractions import Fraction as F
from math import isqrt
import numpy as np
from ledger22 import read,need,save,pin
from late import menus


def verify(A,unit,uncertainty):
    # Invert on zero-total differences. Scale the normalization row equally.
    m,n = A.shape
    V = np.vstack((A,np.full((1,n),unit,dtype=object)))
    approx = np.linalg.pinv(V.astype(float)/unit)
    Q = 1<<48
    B = np.array([[round(float(x)*Q) for x in row] for row in approx],object)
    raw = abs(B@V-(Q*unit)*np.eye(n,dtype=object)).sum(axis=0)
    R = B[:,:-1]
    total = abs(R).sum()
    defect = F(max(raw)+uncertainty*total,Q*unit)
    # ||B u||_1 <= min(entrywise sum, sqrt(m sum_ij |(B B')_ij|)) ||u||_inf
    square = m*abs(R@R.T).sum()
    upper = min(total,isqrt(square)+1)
    norm = F(upper,Q)
    separation = max(F(0),1-defect)/norm
    print(m,n,float(defect),float(separation),"units of tolerance",float(separation*8192))
    return dict(rows=m,n=n,rank_certified=defect<1,defect=str(defect),
                inverse=str(norm),half_gap=str(separation),
                forces_at_target=separation>F(1,8192))


if __name__=="__main__":
    q = read("queries")
    certs = []
    for panel in q["panels"]:
        tables = menus(panel)
        certs.append(dict(prime=verify(tables["prime"],q["scale"],1),
                          sign=verify(tables["sign"],1,0)))
    save("spans",dict(certs=certs,queries=pin("queries.json")))
