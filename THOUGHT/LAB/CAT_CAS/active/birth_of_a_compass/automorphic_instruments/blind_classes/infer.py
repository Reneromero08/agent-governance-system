"""Recover reflection and free local coefficients. Only the gas enters here.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error infer.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: blind reflection and local recovery on class number three fields
OFF-FRAME: supplied integer scales, gamma family and coprime products
"""
from pathlib import Path
from math import isqrt,factorial
import sys,json
from flint import acb,arb,arb_mat,ctx

S = 10**41
U = 10**12
RANGE = range(-8,9)


def need(b,msg):
    if not b:
        raise ValueError(msg)


def box(v):
    def lower(x):
        return int((x*U).lower().floor().unique_fmpz())
    return [lower(v),-lower(-v)]


def bound(y,r,m):
    # Sum over multiples of m, |a_n| <= n.
    t = 2*arb.pi()*m*y
    ratio = 2**(r+1)*(-t).exp()
    need(ratio<1,"geometric")
    return (m*y.sqrt()*t**r*(-t).exp()/(1-ratio)).upper()


def columns(traces):
    pi = arb.pi()
    h = arb(1)/10**40
    raw = [[acb(a,b)/S for a,b in row] for row in traces]
    need(all(len(row)==145 for row in raw),"panel")
    mat = []
    fees = []
    for r in range(5):
        g = [acb(16+r,j).gamma()*(2 if j else 1)/(2*pi) for j in range(145)]
        fees.append((h*sum(map(abs,g))).upper())
        mat.append([[x*y for x,y in zip(row,g)] for row in raw])
    real = arb_mat([[z.real for z in col]+[-z.imag for z in col] for cols in mat for col in cols])
    return real.transpose(),fees


def constants():
    pi = arb.pi()
    period = 2*pi
    # Absolute transform error other than the first alias and reading error.
    need(2*10**7*(-14*period).exp()<arb("1e-29"),"small aliases")
    theta = arb(5)/4
    need(4*arb(10)**10*factorial(19)*theta.cos()**-20*(-144*theta).exp()/
         (1-(-theta).exp())<arb("1e-29"),"t tail")
    return (period.exp(),(period*arb("15.5")).exp())


def grid(d,mat,fees,count,aliases):
    # Rows of the inverse Mellin operator, shared across traces.
    step,charge = aliases
    pi = arb.pi()
    factors,errors,vec = [],[],[]
    for k in RANGE:
        y = (arb(k)/10).exp()/arb(d).sqrt()
        for j in range(4):
            h = y*3**j
            angle = (2*pi*h).log()
            scale = h.sqrt()*(2*pi*h)**-16
            need(h>arb("0.04") and scale<10**10,"height")
            factors.append(scale)
            errors.append([(arb("1e-28")+fees[r]*scale+
                            2*charge*bound(h*step,r,1)).upper() for r in range(5)])
            z = acb(0,-angle).exp()
            w = acb(1)
            values = []
            for _ in range(145):
                values.append(w)
                w *= z
            vec.append([v.real for v in values]+[v.imag for v in values])
    dots = arb_mat(vec)*mat
    for r in range(5):
        rem = [bound((arb(k)/10).exp()/arb(d).sqrt(),r,81) for k in RANGE]
        for i in range(count):
            v = [dots[m,r*count+i]*f+arb(0,errors[m][r]) for m,f in enumerate(factors)]
            yield r,i,v,rem


def fit(v,tail,sign):
    rows,rhs,unc = [],[],[]
    cap = [arb(3)**j for j in range(1,4)]
    for k in range(9):
        if k==0 and sign==1:
            continue
        l,h = 8-k,8+k
        row = [(v[4*h+j]-sign*v[4*l+j])/cap[j-1].sqrt() for j in range(1,4)]
        b = sign*v[4*l]-v[4*h]
        err = (tail[h]+tail[l]+b.rad()+sum(x.rad()*c for x,c in zip(row,cap))).upper()
        if abs(b.mid())>err+sum(abs(x.mid())*c for x,c in zip(row,cap)):
            return None,"single"
        rows.append([x.mid() for x in row])
        rhs.append(b.mid())
        unc.append(err)
    # Any feasible A obeys |rows A - rhs| <= unc. Keep all rows.
    q = arb_mat([[x/u for x in line] for line,u in zip(rows,unc)])
    qt = q.transpose()
    try:
        left = (qt*q).solve(qt)
    except (ValueError,ZeroDivisionError):
        return [],"undecided"
    center = left*arb_mat([[x/u] for x,u in zip(rhs,unc)])
    answer = [center[j,0]+arb(0,sum(map(abs,line)).upper())
              for j,line in enumerate(left.tolist())]
    if any(abs(x)>c for x,c in zip(answer,cap)):
        return None,"cap"
    for a,b,e in zip(rows,rhs,unc):
        if abs(sum(x*c for x,c in zip(a,answer))-b)>e:
            return None,"residual"
    return answer,"survivor"


def scan(traces):
    mat,fees = columns(traces)
    aliases = constants()
    records = [dict(hits=[],counts={}) for _ in traces]
    for d in range(11,121):
        for r,i,v,t in grid(d,mat,fees,len(traces),aliases):
            for sign in (1,-1):
                result,why = fit(v,t,sign)
                counts = records[i]["counts"]
                counts[why] = counts.get(why,0)+1
                if result is not None:
                    records[i]["hits"].append(dict(d=d,r=r,sign=sign,local=list(map(box,result))))
    need(all(sum(a["counts"].values())==1100 for a in records),"coverage")
    return records


def phase(d):
    # Solve the norm and ideal congruence only after recovering D.
    poss = []
    for b in range(1,1+isqrt(108//d)):
        x = isqrt(108-d*b*b)
        for a in (x,-x):
            if a*a+d*b*b==108 and (a-b)%6==0 and b%3:
                poss.append((a,b))
    if len(poss)!=1:
        return None
    a,b = poss[0]
    z = acb(a,b*arb(d).sqrt())
    return z/z.conjugate()


def orient(first,second):
    if len(first["hits"])!=1 or len(second["hits"])!=1:
        return None
    f,g = first["hits"][0],second["hits"][0]
    if f["d"]!=g["d"] or f["r"]!=0 or g["r"]!=3 or not f["local"] or not g["local"]:
        return None
    w = phase(f["d"])
    if w is None:
        return None
    def read(h,j):
        l,u = h["local"][j]
        return arb(l).union(arb(u))/U
    def split(total,rotated,z):
        return acb(total/2,(z.real*total-rotated)/(2*z.imag))
    def pack(z):
        return [box(z.real),box(z.imag)]
    x = split(read(f,0),read(g,0),w)
    mix = x.real**2+x.imag**2
    y = split(read(f,1)-mix,read(g,1)-mix,w*w)
    sham = split(read(f,1),read(g,1),w*w)
    return dict(phase=pack(w),prime=pack(x),square=pack(y),omit=pack(sham),
                defect=pack(x*x-y))


def reader(panel):
    # Group equal initial transcripts before asking for the second channel.
    groups = {}
    for i,pair in enumerate(panel):
        groups.setdefault(str(pair[0]),[]).append(i)
    labels = list(groups.values())
    base = scan([panel[g[0]][0] for g in labels])
    out = [None]*len(panel)
    tasks = []
    for g,res in zip(labels,base):
        for i in g:
            out[i] = dict(initial=res,multiplicity=len(g))
            if len(g)>1:
                tasks.append(i)
    if tasks:
        angular = scan([panel[i][1] for i in tasks])
        for i,a in zip(tasks,angular):
            out[i].update(angular=a,recovery=orient(out[i]["initial"],a))
    return dict(scale=U,extra=tasks,records=out)


if __name__=="__main__":
    ctx.prec=336
    def guard(event,args):
        if event=="open" and args[0] not in ("gas.json","result.json"):
            raise PermissionError(str(args[0]))
    sys.addaudithook(guard)
    try:
        Path("key.json").read_bytes()
        raise ValueError("guard failed")
    except PermissionError:
        pass
    obs = json.loads(Path("gas.json").read_text())
    data = reader(obs)
    path = Path("result.json")
    if sys.argv[1:]==["--check"]:
        need(data==json.loads(path.read_text()),"reader drift")
    elif not sys.argv[1:]:
        with path.open("x") as f:
            f.write(json.dumps(data,indent=1)+"\n")
    else:
        raise ValueError("arguments")
    print([[len(z[k]["hits"]) for k in ("initial","angular") if k in z] for z in data["records"]])
