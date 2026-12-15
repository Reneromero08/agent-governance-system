"""Verify repeated common inputs and fixed-list demand with direct complex roots.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh limit266.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from fractions import Fraction as F
from grade254 import load,check
from drop266 import exercise,Frame,cache,reading,E,ball,TARGET,np,run as earlier
from theory194 import proof
from peel227 import save,mode,encoded,need,digest,lock

SRC = tuple("""
CompassOmit.lean limit266.py TURN266.md turn266.py turn266.json
OMIT266.md omit266.py omit266.json drop266.py drop266.json pick266.json
double261.json direct266.py direct265.py grade261.py grade260.py
coherent262.py worlds261.py sites262.py double261.py grade254.py
peel227.py theory194.py
""".split())


def run():
    old = load("drop266.json")
    check(old["inputs"])
    need(encoded(dict(inputs=old["inputs"],**earlier()))==encoded(old),"Original omissions")
    f = Frame()
    p = load("turn266.json")
    check(p["inputs"])
    ids = p["ids"]
    todo = old["summary"]["base"]["unresolved"]
    need(p["scale"]==10**12 and ids==load("pick266.json")["ids"]==sorted(set(ids))
         and len(ids)==92 and [c["omit"] for c in p["cases"]]==todo,"Dictionary")
    raw = cache().read_bytes()
    need(digest(raw)==load("double261.json")["packet"]["sha256"],"Baseline")
    tape = np.frombuffer(raw,"<i8")
    bank = {j:f.sensor(j) for j in ids}
    need(all(reading(g)==int(tape[j]) for j,(g,_) in bank.items()),"Baseline ticks")
    rows = []
    for c in p["cases"]:
        j = c["omit"]
        take = [k for k in ids if j!=k]
        flat,move = c["half"],c["mean"]
        need(all(type(v)==int for v in flat+move+[c["gain"]])
             and all(abs(v)+abs(m)<=p["scale"] for v,m in zip(flat,move,strict=True)),"Box")
        def vec(q):
            return {k:ball(E*F(v,p["scale"])) for k,v in zip(f.ps,q,strict=True)}
        h = ball(E*F(c["gain"],p["scale"]))
        d,m = vec(flat),vec(move)
        base,logs = exercise(f,bank,take,{},d,h)
        need(all(v==int(tape[i]) for i,v in logs.items()),"Common column")
        alt,_ = exercise(f,bank,take,m,d,h)
        rows.append(dict(omit=j,angle=c["angle"],base=base,shifted=alt))
    allrows = old["rows"]+rows
    def coverage(keys):
        forced = {}
        for r in allrows:
            for k in keys:
                if r[k]["valid"] and r[k]["lower"]>TARGET:
                    forced[r["omit"]] = max(forced.get(r["omit"],0),r[k]["lower"])
        return dict(forced=len(forced),minimum=min(forced.values()),open=sorted(set(ids)-set(forced)))
    summary = dict(common=coverage(["base"]),fixed=coverage(["base","shifted"]),
                   logs=4*91*len(allrows),worlds=4*len(allrows),sites=len(ids))
    need(cache().read_bytes()==raw,"Restoration")
    print("Updated omissions",summary,flush=True)
    return dict(rows=rows,summary=summary,proof=proof("CompassOmit",("hit","adaptive","fixed")))


if __name__=="__main__":
    write = mode()
    src = {k:digest(lock(k)) for k in SRC}
    save("limit266.json",encoded(dict(inputs=src,**run())),write)
