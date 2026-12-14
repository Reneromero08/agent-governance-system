"""Propose angular filters and matching two-world obstructions by linear programming.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh search232.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover three Gaussian weights within a finite angular band
BRANCH_STATUS: OPEN
OFF_MOONSHOT: height limits and finite angular resolution in the Gaussian gas
OFF-FRAME: estimates real weights of a supplied Hecke branch from measured magnitudes
"""

import warnings
import scipy
from peel227 import HERE,digest,encoded,need,mode,save
# (maximum |m| used, height in millionths, |m| hidden, height through
# which the same ambiguity works, also in millionths).
CASES = ((18,30300,17,30800), (23,29000,22,29500),
         (28,28300,27,28500), (33,27700,32,27800),
         (38,27200,37,27300), (50,26930,49,26950),
         (55,26750,54,26800), (99,26445,98,26448),
         (343,26000,223,26000))
SCALE = 10**12
HEIGHT = 10**6
CAP = 3*SCALE//100
ITER = 12


import numpy as np
from scipy.optimize import linprog,OptimizeWarning
from budget229 import representatives

def solve(A,bounds):
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='Unrecognized options detected',category=OptimizeWarning)
        fit = linprog(np.r_[-1.,np.zeros(A.shape[1]-1)], A_ub=np.r_[A,-A],
                      b_ub=np.ones(2*len(A)),bounds=bounds,method='highs-ds',
                      options={'threads':1,'parallel':False,'presolve':True,
                               'primal_feasibility_tolerance':1e-9,
                               'dual_feasibility_tolerance':1e-9})
    if not fit.success:
        raise ValueError(fit.message)
    v,w = np.split(fit.ineqlin.marginals,2)
    return fit.x, 99999*(w-v)

def primes(H):
    return [complex(*p) for p in representatives(H) if p[0]>1 and p[1]>0]

def dual(M,T,H=36):
    # Opposite weights at each conjugate pair. First and third order
    # odd response linearized at zero, checked on the nonlinear model later.
    m = np.arange(1,M+1)
    p = np.array(primes(H))
    A = 2*abs(p)**-6*np.sin(T*np.log(abs(p)))*np.sin(np.outer(4*m,np.angle(p)))
    A -= 2*abs(p)**-18*np.sin(3*T*np.log(abs(p)))*np.sin(np.outer(12*m,np.angle(p)))
    y,u = solve(99999*A,[(-2,2)]*len(p))
    return y,u

def design(M,T,H=26):
    # The dual multipliers yield one filter. Two free offsets force
    # cancellation of the two parity means. Reflect to get the other filter.
    m = np.arange(-M,M+1)
    p = np.array([x for a in primes(H) for x in (a,a.conjugate())])
    z = np.exp(1j*np.outer(4*m,np.angle(p)) + (-6+1j*T)*np.log(abs(p)))
    col = [99999*z.real, (m%2==0)[:,None], (m%2==1)[:,None]]
    bounds = [(None,None)]*2+[(-2,2)]*(len(p)-2)+[(None,None)]*2
    for k in range(2,5):
        h = 2
        # All powers through the last qualifying column, including any gaps.
        h = max(h,max([j+1 for j,v in enumerate(p) if abs(v)**(-6*k)>2e-13],default=0))
        col.append(99999*(z[:,:h]**k).real)
        bounds.extend([(-k*.03,k*.03)]*2+[(-2/k,2/k)]*(h-2))
    x,row = solve(np.column_stack(col),bounds)
    return x[0],row

def search(M,T,L,W):
    y,_ = dual(L,W/HEIGHT)
    need(y[0]>.0300001,"LP witness margin")
    vals = [round(float(a)*.0300001/y[0]*SCALE) for a in y]
    need(vals[0]==30000100000 and all(abs(x)<=2*SCALE for x in vals),"Weights")
    _,u = design(M,T/HEIGHT)
    row = {m:round(float(a)*SCALE) for m,a in zip(range(-M,M+1),u,strict=True) if a}
    for e in (0,1):
        ix = [m for m in row if m%2==e]
        j = max(ix,key=lambda i:abs(row[i]))
        row[j] -= sum(row[i] for i in ix)
    # Choose one even and one odd site to read d. Rank by leading
    # omitted leakage. This ranking has no role in certification.
    sites = sorted(set(row)|{-m for m in row})
    p = np.array([x for a in primes(6)[1:] for x in (a,a.conjugate())])
    z = np.exp(1j*np.outer(4*np.array(sites),np.angle(p))+(-6+1j*T/HEIGHT)*np.log(abs(p))).real
    _,i,j = min((sum(abs(a-b)),i,j) for i,a in enumerate(z) if sites[i]%2==0
                for j,b in enumerate(z) if sites[j]%2==1)
    need(max(sites)==M,"Active boundary")
    return dict(height=T,cap=M,hidden=L,through=W,weights=vals,
                row=[[k,v] for k,v in row.items() if v],pair=[sites[i],sites[j]])


def run(write):
    src = {k:digest((HERE/k).read_bytes()) for k in ("search232.py","budget229.py","peel227.py")}
    rows = [search(*args) for args in CASES]
    print([(r["height"],len(r["row"]),r["pair"]) for r in rows])
    save("search232.json",encoded(dict(inputs=src,rows=rows,scale=SCALE,
                                      scipy=scipy.__version__,numpy=np.__version__)),write)


if __name__=="__main__":
    run(mode())
