"""Solve two copies of a bounded linear system with shared sensor readings.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B questions196.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as F

import numpy as np
from scipy.optimize import linprog

from band196 import P, require
from box194 import inverse
from joint_uncertainty194 import dot, rat

GOAL = F(3,500)


def stack(X,B,y,L,U,k):
    """Two copies, first k coordinates shared. Targets sum to L+U."""
    n = len(B[0])-k
    top = [r+[0]*3 for r in X]
    bottom = [[0,0,-c,0,a,b,d] for a,b,c,d in X]
    noise = [r+[0]*n for r in B]+[r[:k]+[0]*n+r[k:] for r in B]
    rhs = y+[v-r[2]*(L+U) for v,r in zip(y,X,strict=True)]
    return top+bottom,noise,rhs


def locate(X,B,y,center):
    """Propose a basis. All feasibility and optimality claims use exact arithmetic."""
    x,b = [np.array(v,dtype=float) for v in (X,B)]
    u,s,_ = np.linalg.svd(b,full_matrices=False)
    w = u.T/s[:,None]
    q,r = np.linalg.qr(w@x)
    m,n = x.shape
    cost = np.linalg.solve(r.T,-np.eye(n)[2])
    design = np.column_stack((q,w@b))
    # Subtract the center before converting the small rhs to machine precision.
    delta = np.array([float(v-dot(row,center)) for v,row in zip(y,X,strict=True)])
    opt = linprog(np.r_[cost/np.linalg.norm(cost),np.zeros(b.shape[1])],
                  A_eq=design,b_eq=w@delta,bounds=[(None,None)]*n+[(-1,1)]*b.shape[1],
                  method="highs-ds",options={"dual_feasibility_tolerance":1e-10,
                                             "primal_feasibility_tolerance":1e-10})
    require(opt.success,str(opt.message))
    free = []
    for j in np.argsort(np.abs(opt.x[n:]),kind="stable"):
        test = [*free,int(j)]
        basis = np.column_stack((q,design[:,n+np.array(test)]))
        if np.linalg.matrix_rank(basis)==n+len(test):
            free.append(int(j))
        if len(free)==m-n:
            return sorted(free),[int(np.sign(v)) for v in opt.x[n:]]
    raise ValueError("No numerical basis")


def exact(X,B,y,free,signs):
    """Bounded simplex. The dual fixes all coordinates outside the proposed basis."""
    n = len(X[0])
    columns = list(zip(*B,strict=True))
    seen = set()
    for _ in range(60):
        require(len(free)==len(y)-n and tuple(free) not in seen,"Degenerate basis")
        seen.add(tuple(free))
        matrix = [x+[b[j] for j in free] for x,b in zip(X,B,strict=True)]
        inv = inverse(matrix)
        dual = inv[2]
        require([dot(dual,c) for c in zip(*X,strict=True)]==[int(i==2) for i in range(n)],
                "Dual target")
        cost = [dot(dual,c) for c in columns]
        require(all(cost[j]==0 for j in free),"Nonzero free cost")
        # On a zero-cost face any admissible nonbasic value is allowed.
        # Preserve the proposed bound and check the entire witness below.
        z = [-1 if c>0 else 1 if c<0 else (0 if j in free else signs[j])
             for j,c in enumerate(cost)]
        rhs = [v-dot(row,z) for v,row in zip(y,B,strict=True)]
        sol = [dot(row,rhs) for row in inv]
        for j,u in zip(free,sol[n:],strict=True):
            z[j] = u
        bad = next((i for i,j in enumerate(free) if abs(z[j])>1),None)
        if bad is None:
            theta = sol[:n]
            require(max(map(abs,z))<=1 and all(dot(x,theta)+dot(b,z)==v
                    for x,b,v in zip(X,B,y,strict=True)), "Primal infeasible")
            require(theta[2]==dot(dual,y)+sum(map(abs,cost)), "Nonzero gap")
            return theta,dual,free,len(seen)-1,signs
        direction = [(-1 if z[free[bad]]>1 else 1)*v for v in inv[n+bad]]
        steps = [(v,dot(direction,col),j) for j,(v,col) in enumerate(zip(cost,columns,strict=True))
                 if j not in free]
        choices = [(-v/s,j) for v,s,j in steps if s and v*s<0]
        require(bool(choices),"No adjacent basis")
        free = free.copy()
        free[bad] = min(choices)[1]
        free.sort()
    raise ValueError("Pivot budget exhausted")


def sensor(X,B,y,L,U,estimate,labels=P,basis=None):
    k = len(labels)
    D = U-L
    require(D>0 and 0<k<=len(B[0]),"Sensor problem")
    pair = stack(X,B,y,L,U,k)
    a,b,_,d = map(rat,estimate)
    center = [a,b,(L+U)/2,d,a,b,d]
    seed = locate(*pair,center) if basis is None else basis
    theta,dual,free,pivots,signs = exact(*pair,*seed)
    value = theta[2]-L
    require(D/2<=value<=D,"Impossible joint optimum")
    h,g = dual[:len(y)],dual[len(y):]
    col = list(zip(*X,strict=True))
    alpha = dot(h,col[2])
    beta = -dot(g,col[2])
    require(alpha+beta==1 and max(alpha,beta)*D<=value,"Dual weights")
    u,v = [[dot(row,c) for c in zip(*B,strict=True)] for row in (h,g)]
    penalty = [abs(u[j])+abs(v[j])-abs(u[j]+v[j]) for j in range(k)]
    order = sorted(range(k),key=lambda j:(-penalty[j],labels[j]))

    def code(count):
        kept = sorted(order[:count])
        off = [j for j in range(len(u)) if j not in kept]
        A = dot(h,y)-alpha*L+sum(abs(u[j]) for j in off)
        C = dot(g,y)+beta*U+sum(abs(v[j]) for j in off)
        width = A+C+sum(abs(u[j]+v[j]) for j in kept)
        require(width==value+sum(penalty[j] for j in order[count:]),"Released cost")
        # Send low iff A-sum(u[j]*z[j]) <= alpha*width.
        require(alpha>0 and beta>0,"Trivial policy")
        return dict(primes=[labels[j] for j in kept],coefs=[str(u[j]) for j in kept],
                    threshold=str(A-alpha*width),width=str(width),
                    low=str(L+width/2),high=str(U-width/2))

    result = dict(value=str(value),free=free,signs=signs,pivots=pivots,alpha=str(alpha),full=None,reduced=None)
    if value<D:
        result["full"] = code(k)
    if value<=GOAL<D:
        size = next(i for i in range(k+1) if value+sum(penalty[j] for j in order[i:])<=GOAL)
        require(size>0,"Incompatible zero-bit width")
        result["reduced"] = code(size)
    return result


def read(code,residues):
    total = sum(F(c)*residues[p] for p,c in zip(code["primes"],code["coefs"],strict=True))
    bit = "low" if total>=F(code["threshold"]) else "high"
    return bit,F(code[bit])
