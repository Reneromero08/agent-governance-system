"""Exact check of the inferred transfer operators against direct counts.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
import hashlib
import json
from math import gcd,isqrt
from pathlib import Path
import sys
from sympy import Matrix, Symbol, factor

HERE = Path(__file__).resolve().parent
PIN = "d4e13e423a8ae992deee7f81b47939e2cb165b88b8c691d1f185a9015c72ef2e"
N = 256


def require(ok,why):
    if not ok:
        raise ValueError(why)


def shell(f):
    a,b,c = f
    require(0<=b<=a<=c,"reduction")
    # 2Q >= x^2 + y^2 in reduced coordinates. Count one point per sign orbit.
    limit = isqrt(2*N)
    result = [0]*(N+1)
    for y in range(limit+1):
        for x in range(-limit if y else 1,limit+1):
            n = a*x*x+b*x*y+c*y*y
            if n<=N:
                result[n] += 1
    return result


def audit(row):
    d = 4*row["seed"][2]-1
    t = Matrix(row["operator"])
    size = t.rows
    a = Matrix([shell(f) for f in row["forms"]])
    g = Matrix([shell(f) for f in row["lifts"]])
    zero = Matrix.zeros(size,1)
    for j in range(9):
        require(a[:,2**j]==Matrix(row["base_powers"][j]),("base",d,j))
        require(g[:,2**j]==Matrix(row["restricted_powers"][j]),("lift",d,j))
    for n in range(1,N+1):
        h = a[:,n//2] if n%2==0 else zero
        k = a[:,n//4] if n%4==0 else zero
        require(g[:,n]==a[:,n]-t*h+2*k,("transfer",d,n))
        if n%2==0:
            require(a[:,n]==t*h-k,("base recurrence",d,n))
    require(t[1,0]==1,"negative control requires the first back edge")
    sham = t.copy()
    sham[1,0] -= 1
    require(sham*a[:,1]!=a[:,2],"edge removal inert")
    # Recheck the initial shell disagreement and quantify a direct full-bank sensor.
    first = next(i for i in range(1,N+1) if a[0,i]!=g[0,i])
    require(first==row["seed"][2],"first shell")
    require(a[:,2]!=g[:,2],"full bank should split immediately")
    info = dict(discriminant=-d,dimension=size,principal_first=first,
                entire_bank_first=2,edge_removal_failed=True,missing=len(row["missing"]),
                powers_checked=9,columns_checked=N,decision=row["decision"])
    if d==231:
        require(row["decision"]=="abstain_global" and row["missing"],"unearned closure")
        return info
    require(row["decision"]=="orbit_complete" and not row["missing"],"missed orbit")
    x = Symbol("x")
    chi = t.charpoly(x).as_poly()
    require(chi.gcd(chi.diff()).degree()==0,"repeated spectrum")
    # For any left eigenrow v normalized at the principal column,
    # v*A(n) equals p_n(lambda) if A(n)=p_n(T)*A(1).
    powers = [Matrix.eye(size)]
    for _ in range(size-1):
        powers.append(t*powers[-1])
    k = Matrix.hstack(*(p*a[:,1] for p in powers))
    require(abs(k.det())==1,"non-unimodular Krylov basis")
    polys = k.inv()*a
    lifted = k.inv()*g
    cross = 0
    raw_fail = None
    for i in range(2,isqrt(N)+1):
        p = sum((powers[j]*polys[j,i] for j in range(size)),Matrix.zeros(size))
        q = sum((powers[j]*lifted[j,i] for j in range(size)),Matrix.zeros(size))
        for j in range(i+1,N//i+1):
            if gcd(i,j)!=1:
                continue
            cross += 1
            if raw_fail is None and a[0,i]*a[0,j]!=a[0,i*j]:
                raw_fail=[i,j]
            require(p*a[:,j]==a[:,i*j] and q*g[:,j]==g[:,i*j],("product",d,i,j))
    require(raw_fail is not None,"raw control did not break")
    info.update(charpoly=str(factor(chi.as_expr())),coprime_pairs=cross,
                raw_first_failure=raw_fail,
                projected=[list(map(int,polys[:,n])) for n in (1,2,4,8)],
                restricted=[list(map(int,lifted[:,n])) for n in (1,2,4,8)])
    if d==23:
        require(list(Matrix([[1,-1]])*a[:,[2,3,6]])==[-1,-1,1],"Z23 mode")
        require(list(Matrix([[1,-1]])*g[:,[2,4,8]])==[0,1,-1],"Z92 mode")
    return info


if __name__=="__main__":
    location = HERE/"geometry.json"
    require(hashlib.sha256(location.read_bytes()).hexdigest()==PIN,"prediction drift")
    rows = [audit(row) for row in json.loads(location.read_text())]
    output = HERE/"audit.json"
    if sys.argv[1:]==["--record"]:
        with output.open("x") as f:
            f.write(json.dumps(rows,indent=2)+"\n")
    elif sys.argv[1:]!=["--check"] or rows!=json.loads(output.read_text()):
        raise ValueError("result drift")
    for a in rows:
        print(a["discriminant"],a["decision"],a.get("charpoly"),a.get("coprime_pairs"))
