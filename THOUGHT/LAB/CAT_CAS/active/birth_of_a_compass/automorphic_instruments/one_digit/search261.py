"""Use boundary moments to propose locations and disjoint Taylor disks to certify them.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh locate261.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations
import numpy as np
from flint import arb,acb_poly
from contour260 import A,B,H,K,X0,Y0,Q,point,low,PRICE,VERTICES
from frame257 import ball
from peel227 import need

LADDER = tuple(sorted({2**k for k in range(16)}|{1000,3000,10000,30000}))
OFFSET = complex(float(X0),float(Y0))
DEGREES = (8,16,32,64,128,256)
LIMIT = 16


def gap(z):
    x,y = z
    return int(min(x-A*Q,B*Q-x,y-H*Q,K*Q-y))


def separate(p,q):
    (x,y),(a,b) = p["center"],q["center"]
    return (x-a)**2+(y-b)**2>(p["radius"]+q["radius"])**2


@lru_cache(maxsize=len(DEGREES))
def panels(n):
    nodes,weights = np.polynomial.legendre.leggauss(n)
    z,w = [],[]
    for (x,y),(u,v) in zip(VERTICES,VERTICES[1:]+VERTICES[:1],strict=True):
        a,b = complex(x,y)-OFFSET,complex(u,v)-OFFSET
        z.extend((a+b)/2+nodes*(b-a)/2)
        w.extend(weights*(b-a)/(4j*np.pi))
    return np.array(z),np.array(w)


def roots_from_power_sums(sums):
    # For a monic polynomial with coefficients a_k in descending order,
    # k*a_k = -sum_{j=1..k} a_{k-j} S_j.
    a = [1+0j]
    for k in range(1,len(sums)+1):
        a.append(-sum(a[k-j]*sums[j-1] for j in range(1,k+1))/k)
    return np.roots(a)


class Guesses:
    def __init__(self,p):
        self.c = np.array([complex(t) for t in p.coeffs()])
        self.d = self.c[1:]*np.arange(1,len(self.c))
        self.sampled = self.polished = self.guessed = self.excluded = 0
        self.local = self.failed = 0

    def bill(self):
        return dict(sampled=self.sampled,polished=self.polished,
                    pairs=self.sampled+self.polished,seeds=self.guessed,
                    local=self.local,excluded=self.excluded,failed=self.failed)

    def at(self,z):
        f = np.polynomial.polynomial.polyval
        return f(z,self.c),f(z,self.d)

    def polish(self,z):
        self.guessed += len(z)
        candidates = set()
        for _ in range(LIMIT):
            z = z[np.isfinite(z) & (np.abs(z)<7)]
            if len(z)==0:
                break
            self.polished += len(z)
            y,q = self.at(z)
            ok = (abs(y)<1e-11) & (abs(q)>1e-10)
            for w in z[ok]+OFFSET:
                xy = int(round(w.real*Q)),int(round(w.imag*Q))
                if gap(xy)>0:
                    candidates.add(xy)
            step = ~ok & (abs(q)>1e-12)
            z = z[step]-y[step]/q[step]
        return candidates

    def propose(self,count,n):
        z,w = panels(n)
        f,d = self.at(z)
        self.sampled += len(z)
        if np.min(abs(f))<1e-13:
            self.failed += 1
            return set()
        t = w*d/f
        sums = [np.sum(t*(z/7)**k) for k in range(1,count+1)]
        if not np.all(np.isfinite(sums)):
            self.failed += 1
            return set()
        try:
            seeds = 7*roots_from_power_sums(sums)
        except np.linalg.LinAlgError:
            self.failed += 1
            return set()
        return self.polish(seeds)

    def fallback(self,reader):
        seeds = []
        def visit(x,u,y,v,k):
            center = point((x+u)/2-X0,(y+v)/2-Y0)
            local = reader.poly(acb_poly([center,1]))
            self.local += 1
            r = ball(((x-u)**2+(y-v)**2)/4).sqrt()
            high = arb(0)
            for q in reversed(local.coeffs()[1:]):
                high = high*r+abs(q)
            err = reader.limits(int(x*Q))[2]
            # Control the entire box by its leftmost real part.
            if (abs(local[0])-high*r)*PRICE>err+1:
                self.excluded += 1
                return
            if k==10:
                seeds.append(complex(center))
            elif u-x>=v-y:
                visit(x,(x+u)/2,y,v,k+1)
                visit((x+u)/2,u,y,v,k+1)
            else:
                visit(x,u,y,(y+v)/2,k+1)
                visit(x,u,(y+v)/2,v,k+1)
        visit(A,B,H,K,0)
        return self.polish(np.array(seeds,dtype=complex))


class Reader:
    def __init__(self,p,budget,joint):
        self.poly,self.budget,self.joint = p,budget,joint
        self.expansions = {}
        self.queries = {}

    def limits(self,left):
        return self.budget.limits(left,self.joint)

    def data(self,z):
        if z not in self.expansions:
            t = point(F(z[0],Q)-X0,F(z[1],Q)-Y0)
            self.expansions[z] = tuple(abs(c) for c in self.poly(acb_poly([t,1])).coeffs())
        return self.expansions[z]

    def disk(self,z,r,k=1):
        need(0<r<gap(z),"Strict containment")
        key = z,r,k
        if key not in self.queries:
            coeff = self.data(z)
            h = arb(r)/Q
            v = arb(0)
            # Subtract every term but the kth. One output tick covers
            # the uniform truncation of the global Taylor approximation.
            for j in range(len(coeff)-1,-1,-1):
                v = v*h+(coeff[j] if j==k else -coeff[j])
            reserve = low(PRICE*v)-1
            charges = self.limits(z[0]-r)
            self.queries[key] = [reserve-u for u in charges]
        return self.queries[key]

    def trial(self,z):
        found = [None]*3
        best = [None]*3
        for r in LADDER:
            if r>=gap(z):
                break
            values = self.disk(z,r)
            for i,m in enumerate(values):
                if best[i] is None or m>best[i]:
                    best[i] = m
                if m>0 and found[i] is None:
                    found[i] = dict(center=list(z),radius=r,count=1,slack=m)
            if all(found):
                break
        return dict(center=list(z),first=found,best_checked=best)

    def grouped(self,points,prior,left):
        # Resolve multiplicity on a disk only if its kth Taylor term wins.
        if left<2:
            return []
        active = [p for p in points if all(separate(dict(center=p,radius=0),s) for s in prior)]
        centers = set(active)
        for (x,y),(a,b) in combinations(active,2):
            if (x-a)**2+(y-b)**2<=(2*max(LADDER))**2:
                centers.add(((x+a)//2,(y+b)//2))
        groups = []
        for z in sorted(centers):
            for r in LADDER:
                if r>=gap(z) or left<2:
                    break
                if not all(separate(dict(center=z,radius=r),s) for s in prior+groups):
                    continue
                for k in range(2,left+1):
                    slack = self.disk(z,r,k)[2]
                    if slack>0:
                        groups.append(dict(center=list(z),radius=r,count=k,slack=slack))
                        left -= k
                        break
        return groups


def select(candidates):
    out = []
    for item in sorted(candidates,key=lambda c:(c["radius"],c["center"])):
        if all(separate(item,p) for p in out):
            out.append(item)
    return out


def arms(trials):
    return [select([row["first"][i] for row in trials if row["first"][i]]) for i in range(3)]
