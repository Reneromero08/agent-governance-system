"""Discover a cyclic model from a partial Primon oracle. No numerical rank cutoff.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh infer279.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover the forced reachable space and test an unknown reflection
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: conditional interval moment analysis and exact software controls
"""
from fractions import Fraction as Q
from pathlib import Path
from hashlib import sha256
from itertools import groupby
import json
import sys
sys.path.insert(0,str(Path("../../knowability_reports").resolve()))
import weir

WEIR = "../../knowability_reports/weir.py"
OLD = [f"powers278_{i}.json" for i in range(3)]
WORDS = ["aab","aac","aB","aC","bC","aA","bB","cC","aaB","aaC","aaA","aaaA","aaAA"]
HELD = ["aaaa","bb","cc","bc"]
S = 10**16
PREFIX = ("0","00","000","1","2","01","02")


def check(test,msg):
    if not test:
        raise ValueError(msg)


def packed(x):
    return (json.dumps(x,sort_keys=True,indent=1,allow_nan=False)+"\n").encode("ascii")


def digest(b):
    return sha256(b).hexdigest()


def pin(f):
    return digest(Path(f).read_bytes())


def save(path,obj):
    data = packed(obj)
    if sys.argv[1:]==["--write"]:
        with Path(path).open("xb") as f:
            f.write(data)
    else:
        check(sys.argv[1:]==["--check"],"mode")
    check(Path(path).read_bytes()==data,path)


def bank():
    rows = []
    for f in OLD:
        d = json.loads(Path(f).read_bytes())
        check(d["scale"]==S,"unit")
        rows.extend(d["rows"])
    rows.sort(key=lambda row:row["id"])
    check([r["id"] for r in rows]==list(range(76)),"coverage")
    return rows


def raw(row):
    c = [[Q(k,S) for k in z] for z in row["coeff"]]
    constant = [Q(1)]*2
    def add(v,u,k):
        return [x+k*y for x,y in zip(v,u,strict=True)]
    return {"":constant,"0":c[0],"00":add(c[1],constant,1),
            "000":add(c[2],c[0],2),"0000":add(add(c[3],c[1],3),constant,2),
            "1":c[4],"2":c[5],"01":c[6],"02":c[7],"12":c[8],
            "11":add(c[9],constant,1),"22":add(c[10],constant,1)}


def naive(full):
    calls = []
    def ask(word):
        key = "".join(sorted(word.replace("3","")))
        calls.append(key)
        if key not in full:
            raise KeyError(key)
        return sum(full[key])/2
    try:
        out = weir.learn([],ask,"direct")
        state = out["status"]
    except AssertionError:
        state = "negative"
    except KeyError:
        state = "missing"
    return [state,calls]


def solve(matrix,rhs):
    rows = [list(u)+[v] for u,v in zip(matrix,rhs,strict=True)]
    for i in range(len(rows)):
        p = rows[i][i]
        check(p>0,"positive definite prefix required")
        rows[i] = [z/p for z in rows[i]]
        for j in range(len(rows)):
            if i!=j:
                rows[j] = [a-rows[j][i]*b for a,b in zip(rows[j],rows[i],strict=True)]
    return [r[-1] for r in rows]


def dot(u,v):
    return sum(x*y for x,y in zip(u,v,strict=True))


def times(M,v):
    return [dot(r,v) for r in M]


def interval_rank(ask):
    # Interval LDL without pivoting. A leading positive block forces
    # its dimension even when no complete finite realization is known.
    def sub(a,b):
        return (a[0]-b[1],a[1]-b[0])
    def mul(a,b):
        z = [x*y for x in a for y in b]
        return (min(z),max(z))
    pivots,L = [],[]
    j = 0
    while True:
        row = []
        if ask("0"*(2*j)) is None:
            return j,pivots,"unmeasured"
        for k in range(j+1):
            v = ask("0"*(j+k))
            for h in range(k):
                v = sub(v,mul(pivots[h],mul(row[h],row[h] if j==k else L[k][h])))
            if k<j:
                row.append(mul(v,(1/pivots[k][1],1/pivots[k][0])))
            else:
                if v[0]<=0:
                    check(v[1]>=0,"nonpositive input")
                    return j,pivots,"boundary"
                pivots.append(v)
        L.append(row)
        j += 1


class Model:
    def __init__(self,ask,sym):
        n,pivots,stop = interval_rank(ask)
        self.n,self.pivots,self.stop = n,pivots,stop
        def get(w):
            z = ask(w)
            check(z is not None,"insufficient cyclic columns")
            return sum(z)/2
        m = [get("0"*i) for i in range(2*n)]
        self.offset = m[1]
        if sym:
            # Separate symmetry hypothesis. A centered third moment
            # of zero fixes one raw moment, never a measured target.
            t = 3*m[1]*m[2]-2*m[1]**3
            a,b = ask("000")
            check(a<=t<=b,"symmetric completion refused")
            if len(m)>3:
                m[3] = t
        G = [m[j:j+n] for j in range(n)]
        self.means = m[:n]
        self.e = [Q(i==0) for i in range(n)]
        # Columns of multiplication by A in the discovered power basis.
        self.A = [[Q(i==j+1) for j in range(n-1)]+[z]
                  for i,z in enumerate(solve(G,m[n:]))]
        self.coef = {}
        self.mu = {}
        for j,k in enumerate("abc"):
            rhs = m[1:n+1] if j==0 else [get("0"*l+str(j)) for l in range(n)]
            self.coef[k] = solve(G,rhs)
            self.mu[k] = rhs[0]

    def apply(self,k,v):
        if k=="d":
            return v
        r = [Q(0)]*self.n
        for w in reversed(self.coef[k.lower()]):
            r = [x+w*y for x,y in zip(times(self.A,r),v,strict=True)]
        if k.isupper():
            r = [2*self.mu[k.lower()]*x-y for x,y in zip(v,r,strict=True)]
        return r

    def echo(self,w):
        v = self.e
        for j in w:
            v = self.apply("abcd"[int(j)],v)
        return dot(self.means,v)

    def hecke(self,word):
        v = self.e
        for k,g in groupby(sorted(word)):
            prev = [Q(0)]*self.n
            for _ in g:
                prev,v = v,[x-y for x,y in zip(self.apply(k,v),prev,strict=True)]
        return dot(self.means,v)


def learn(data,sym):
    asks = []
    def query(w):
        if w not in asks:
            asks.append(w)
        return data.get(w)
    m = Model(query,sym)
    calls = []
    def ask(w):
        calls.append(w)
        return m.echo(w)
    result = weir.learn([],ask,"direct")
    check(result["status"]=="closed" and len(result["words"])==m.n,"model order")
    check(all(a<=m.echo(w)<=b for w,(a,b) in data.items()),"training read")
    return m,dict(queries=asks,forced=m.n,stop=m.stop,basis=result["words"],
                  calls=calls,trace=result["trace"],A=m.A,polynomials=m.coef)


def run():
    check(__debug__ and Path(weir.__file__).resolve()==Path(WEIR).resolve(),"Weir")
    pins = {f:pin(f) for f in ["PLAN279.md","infer279.py",WEIR,*OLD]}
    out = []
    for r in bank():
        signals = raw(r)
        data = {k:signals[k] for k in ("",*PREFIX)}
        model,log = learn(data,False)
        sym,slog = learn(data,True)
        predictions = {w:[model.hecke(w.lower()),sym.hecke(w.lower()),sym.hecke(w)]
                       for w in HELD+WORDS}
        out.append(json.loads(json.dumps(dict(id=r["id"],live=log,symmetric=slog,
                    predictions=predictions),default=str)))
    return dict(inputs=pins,rows=out)


if __name__=="__main__":
    forecast = run()
    save("forecast279.json",forecast)
    print("Sealed",len(forecast["rows"]),pin("forecast279.json"))
