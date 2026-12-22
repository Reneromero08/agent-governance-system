"""Cross a fixed signal with archived precision profiles. No model update.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify289.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 separate signal and precision effects on uncertainty masks
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: crossed counterfactual precision profiles on the archived readouts
"""
from base64 import b64encode
from fractions import Fraction
from pathlib import Path
import json
import zlib

from design282 import check,pin,save
from blocks288 import PANELS, TESTS, families
from instrument287 import ACTIONS, PAD, Q, archive, context, query, verify
from exchange289 import blocks, controls, decompose, witnesses

PINS = {
    "PLAN289.md":"da345173ea076dbfdd9690551b3d71bb03ef00921350118f326f5082fa80a523",
    "events288.json":"10a9ed1e6100b5301f00aaf8cb58c60b469e64d1f6e40e8836fb46aec1e1b779",
    "sealed288.json":"d352a2a753027f1275d10946463b522cb5bd91a0543dbeeb650dca694539919f",
    "sealed286.json":"da13f21aa54bed9f5ca33f8d6b712a74c78f39f48b17593897f5584972b80deb",
}
VIEWS = ("residual","upstream","rank","gas","angular")


def load(path):
    return json.loads(Path(path).read_bytes())


def mask(bits):
    return sum(1<<i for i,x in enumerate(bits) if x)


def row(read,pair):
    x = context(read,pair)
    y = [query(read,pair,k) for k in TESTS]
    endpoints = [verify(x,k,r)[0] for k,r in enumerate(y)]
    # Residual midpoint and radius units are 1/(4 Q^2).
    c = tuple(l+h for l,h in endpoints)
    r = tuple(h-l for l,h in endpoints)
    raw = x+[v for two in y for v in two]
    sign = [int(l>0)-int(h<0) for l,h in endpoints]
    return c,r,tuple(l+h for l,h in raw),tuple(h-l for l,h in raw),sign


def upstream(c,r):
    # c,r hold twice the center and radius in the original coefficient units.
    # Replace raw widths BEFORE forming the square/rectangle interval.
    z = [(a-b,a+b) for a,b in zip(c[:3],r[:3],strict=True)]
    value = 0
    for k,(i,j) in enumerate(ACTIONS):
        v = [a*b for a in z[i] for b in z[j]]
        if i==j and z[i][0]<=0<=z[i][1]:
            v.append(0)
        n = 3+2*k
        mid = (c[n]+c[n+1]+2*Q*(i==j))*Q
        err = (r[n]+r[n+1])*Q
        if mid-err>max(v) or mid+err<min(v):
            value |= 1<<k
    return value


def crosses(center,radii):
    # Compare exactly, including the binary floating values stored in 286.
    ratios = [abs(Fraction(u)).as_integer_ratio() for u in center]
    return bytes(mask(n>d*w for (n,d),w in zip(ratios,r,strict=True)) for r in radii)


def rank(delta):
    return tuple(Fraction(99,10000)*delta[i]*delta[j] for i,j in ACTIONS)


def guaranteed(raw_a,raw_b,radii):
    # Bound |D| for any coefficients inside the original singleton boxes.
    # Remove the synthetic pad, convert to 2Q units and bound each |contrast|.
    bounds = []
    for (l,h),(s,t) in zip(raw_a,raw_b,strict=True):
        low,high = 2*(l-t+2*PAD),2*(h-s-2*PAD)
        check(low<=high,"width")
        bounds.append((max(0,low,-high),max(abs(low),abs(high))))
    limits = [(99*bounds[i][0]*bounds[j][0],99*bounds[i][1]*bounds[j][1])
              for i,j in ACTIONS]
    return [(mask(l>10000*t for (l,h),t in zip(limits,r)),
             mask(h<=10000*t for (l,h),t in zip(limits,r))) for r in radii]


def experiment(read,odd,pairs,signs,obs,donors):
    tables = {k:[] for k in VIEWS}
    radii = [d[1] for d in donors]
    keys,original,proof = [],[],[]
    for (a,b),s,letters in zip(pairs,signs,obs,strict=True):
        c,r,raw,width,y = row(read,(a,b))
        want = mask(y)
        check(y==letters and crosses(c,[r])[0]==want==upstream(raw,width),"matched")
        keys.append((a,*s[3:]))
        original.append(want)
        old = list(width)
        loan = old.copy()
        try:
            tables["residual"].append(crosses(c,radii))
            column = bytearray()
            for d in donors:
                loan[:] = d[3]
                column.append(upstream(raw,loan))
            tables["upstream"].append(bytes(column))
        finally:
            loan[:] = old
        check(tuple(loan)==width and upstream(raw,loan)==want,"restore")
        x,z = (context(read,(i,i)) for i in (a,b))
        delta = [sum(l)-sum(t) for l,t in zip(x,z)]
        check([1 if u>0 else -1 if u<0 else 0 for u in rank(delta)]==s,"sign")
        mid = crosses(rank(delta),radii)
        tables["rank"].append(mid)
        valid = guaranteed(x,z,radii)
        check(all((m&on)==on and not (m&off) for m,(on,off) in zip(mid,valid)),"bound")
        proof.append(valid)
        for name in ("gas","angular"):
            va,vb = (odd[i][name]["mu"] for i in (a,b))
            diff = [2*Q*(Fraction(u)-Fraction(v)) for u,v in zip(va,vb,strict=True)]
            tables[name].append(crosses(rank(diff),radii))
    return keys,original,tables,proof


def summarize(keys,native,tables,proof,expected):
    d = len(tables["residual"][0])
    by_view = {}
    for name,table in tables.items():
        info = decompose(keys,table)
        labels = info.pop("components")
        pairs = witnesses(keys,native,table,labels)
        old = [r for r in pairs if r[2]]
        check(len(old)==expected,"288 reconstruction")
        summary = dict(info=info,any=sum(t[3]>0 for t in old),
                       all_common=sum(t[3]==d for t in old),
                       all_hidden=sum(t[4] for t in old),
                       common_label=sum(t[5] for t in old),
                       old_splits=sum(t[3] for t in old),
                       new_splits=sum(t[3] for t in pairs if not t[2]),
                       disagreements=sum(u!=v for a,b in zip(table,tables["residual"])
                                         for u,v in zip(a,b)))
        print(name,{k:round(v,5) for k,v in info.items()},summary["all_common"],
              summary["all_hidden"],summary["old_splits"],summary["disagreements"])
        by_view[name] = dict(summary=summary,components=labels,pairs=pairs,
            masks=b64encode(zlib.compress(b"".join(table),9)).decode("ascii"))
    # Check both negative controls in the actual public contexts.
    base = tables["residual"]
    constant_x = list(base)
    for g in blocks(keys):
        for i in g:
            constant_x[i] = base[g[0]]
    check(abs(decompose(keys,constant_x)["wave"])<1e-10,"fixed signal")
    constant_r = [bytes([row[0]])*2 for row in base]
    check(abs(decompose(keys,constant_r)["reader"])<1e-10,"fixed profile")
    guaranteed_splits = []
    for i,j,old,diff,_,_ in by_view["rank"]["pairs"]:
        count = sum(bool((p&v)|(q&u)) for (p,q),(u,v) in zip(proof[i],proof[j],strict=True))
        check(count<=diff,"exclusion")
        guaranteed_splits.append([i,j,old,count])
    print("guaranteed",sum(w for _,_,hit,w in guaranteed_splits if hit),
          "all",sum(hit and w==d for _,_,hit,w in guaranteed_splits))
    return dict(public=keys,original=native,views=by_view,certificates=guaranteed_splits)


def run():
    controls()
    for path,h in PINS.items():
        check(pin(path)==h,"wrong study")
    seal = load("sealed288.json")
    old = load("events288.json")
    gas = load("sealed286.json")
    for receipt in (seal,gas):
        check(all(pin(p)==h for p,h in receipt["inputs"].items()),"prior inputs")
    check([v["id"] for v in gas["rows"]]==list(range(76)),"binding")
    read = archive()
    donor_ids = [(a,b) for a,ids in families(PANELS[0]) for b in ids]
    donors = [row(read,p) for p in donor_ids]
    check(len(donors)==722,"donors")
    out = dict(inputs=PINS,profiles=donor_ids,panels=[])
    for panel,sl,expected in zip(PANELS[1:],(slice(0,162),slice(162,362)),(162,169),strict=True):
        pairs = [(a,b) for a,ids in families(panel) for b in ids]
        check(pairs==list(map(tuple,seal["pairs"][sl])),"order")
        result = experiment(read,gas["rows"],pairs,seal["predictions"]["sign"][sl],
                            old["replies"][sl],donors)
        out["panels"].append(dict(pairs=pairs,**summarize(*result,expected)))
    save("cross289.json",out)


if __name__=="__main__":
    run()
