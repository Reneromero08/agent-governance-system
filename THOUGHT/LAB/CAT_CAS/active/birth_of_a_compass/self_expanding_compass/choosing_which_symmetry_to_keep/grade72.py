"""Independent physical and analytical checks after the choices are frozen.

FRAME: bridge
CONSTRUCTION INPUTS: clock alphabet, unresolved public row families, three-site grammar, paid calibration replies, miniature labelled families and tariffs
VERIFICATION INPUTS: locked choices, hidden responses, all offsets, complete substitution balls, distinct rivals and restoration
CARRIER: catalytic_tape
REPRO: python -B run72.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, which phase symmetries can a reader learn to preserve or break
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic calibration and single-fault deployment using a reversible neural register
"""
import numpy as np
from math import gcd
from expert72 import fits,proof,demand,build
from worlds72 import panel,raw


def validate(p,e,device,result):
    u,g = device
    q = p**e
    n = result["paid"]//2
    possible = fits(g,p,e)
    if not possible:
        assert result["kind"]=="blocked" and 0<n<=q
        assert demand(g[:n],p,e)==result["required"]>q and demand(g[:n-1],p,e)<=q
        return dict(possible=0,paid=2*n)
    assert n==q and result["kind"]=="build"
    z = [(v+x)%q for v,x in zip(u,result["program"],strict=True)]
    assert sorted(z)==list(range(q)) and z==build(g,p,e)
    # Independent certificate scalable to large q. Slopes agree for
    # every intercept class one level coarser, including the root.
    for j in range(e):
        mod = p**j
        seen = {}
        for y,s in zip(z,g,strict=True):
            digit = s%(p*mod)
            assert seen.setdefault(y%mod,digit)==digit
    if q<=128:
        assert proof(g,z)
    return dict(possible=1,paid=2*n)


def histories(matrix,q):
    # Sort absolute words in buckets of their first symbol. Even a
    # length-14 word at q=27 fits after putting the leading symbol in
    # its own bucket. Generate replacement errors on that symbol too.
    n = matrix.shape[1]
    assert n<=14 and q**(n-1)<2**63
    scales = q**np.arange(n-1,dtype=np.int64)
    suffix = matrix[:,1:]@scales
    checked = 0
    ok = True
    for a in range(q):
        # For an initial value other than a, the sole possible edit is
        # to replace it by a. For initial value a include the clean word.
        inside = matrix[:,0]==a
        v = matrix[inside,1:]
        s = suffix[inside]
        blocks = [suffix]
        for j,k in enumerate(scales):
            blocks.extend(s+k*(((v[:,j]+c)%q)-v[:,j]) for c in range(1,q))
        joined = np.concatenate(blocks)
        ok &= len(np.unique(joined))==len(joined)
        checked += len(joined)
    assert checked==len(matrix)*(1+n*(q-1))
    return int(ok),checked


def physical(task,device,f,path):
    q = len(f)
    x = task["x"]
    assert {tuple([i]*8) for i in range(q)}<=set(map(tuple,x))
    assert all(task["t"][i*(q*q+q+1)]==i for i in range(q))
    contacts = path["actions"]
    assert len(contacts)==len({tuple(sorted(a[1:])) for a in contacts})<=6
    lines = []
    for row in x:
        for d in range(q):
            y = [(v+d)%q for v in row]
            for flag,i,j,k in contacts:
                assert flag in (0,1) and len({i,j,k})==3 and min(i,j,k)>=0 and max(i,j,k)<8
                t = task["t"][(row[i]*q+row[j])*q+row[k]]
                r = (t+d)%q
                y.append((raw(device,t,r)+f[t])%q if flag else r)
            lines.append(y)
    ok,events = histories(np.asarray(lines,dtype=np.int64),q)
    assert ok==path["ok"]
    return dict(ok=ok,events=events,contacts=len(contacts))


def uniform(u,g):
    # No iteration over response tables. All affine intercepts have
    # identical collision sets, so one shift per slope is enough.
    q = len(g)
    return [k for k in range(q) if all(
        (u[i]+k*i-u[j]-k*j)%gcd(g[i]-g[j],q)!=0
        for i in range(q) for j in range(i))]


def verify(entry,key,device):
    p,e,kind,i = key
    q = p**e
    rank = validate(p,e,device,entry["reader"])
    task = panel(key)
    assert all(task["t"][j*(q*q+q+1)]==j for j in range(q))
    assert {tuple([t]*8) for t in range(q)}<=set(map(tuple,task["x"]))
    slopes = uniform(*device)
    if not rank["possible"]:
        assert not slopes and "choices" not in entry
        return rank
    menu = entry["catalog"]
    assert ("step" in menu["book"])==bool(slopes)
    ranks = {}
    for arm,path in menu["book"].items():
        if arm=="step":
            assert menu["step"] in slopes
            f = [t*menu["step"]%q for t in range(q)]
        else:
            f = entry["reader"]["program"]
        ranks[arm] = physical(task,device,f,path)
    return dict(rank,slopes=slopes,arms=ranks)
