"""Verify every inserted opposition and any complete support proof.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh confirm265.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from live265 import expand,SRC as BASE
from audit265 import support
from grade254 import load,check
from whole265 import families
from judge265 import Frame,integer,evaluate
from peel227 import mode,save,encoded,need,digest,lock

SRC = BASE+("live265.json","confirm265.py")


def rebuild(p,g,f,A):
    out = []
    for r in p["trials"]:
        need(r["start"]==len(g) and r["requests"]==len(r["work"]),"Bank size")
        accepted = []
        for b in r["work"]:
            guard = set(b["guard"])
            need(len(guard)==len(b["guard"])<r["depth"] and
                 all(not guard.isdisjoint(s) for s in g),"Guard")
            if b["chosen"] is not None:
                sites,w = evaluate(f,A,b["q"])
                need(w["mask"]==b["mask"] and w["size"]==b["size"] and
                     guard.isdisjoint(sites) and b["index"]==len(g),"Proof binding")
                g.append(tuple(sites))
                accepted.append(w)
        need(r["end"]==len(g) and digest(encoded(g))==r["groups"],"Full bank")
        valid = all(t["ok"] for t in accepted)
        nodes = expand(r["dag"])
        need(len(nodes)==r["count"],"Serialization")
        cert = None
        if r["status"]=="proof":
            need(valid,"Unproved")
            cert = support(g,dict(r,nodes=nodes))
        elif r["status"]=="list":
            a = r["answer"]
            need(len(set(a))==len(a)<r["depth"] and
                 all(set(a).intersection(s) for s in g),"List")
        else:
            need((r["status"]=="states" and r["visits"]==p["cap"]) or
                 (r["status"]=="requests" and r["requests"]==p["questions"]),"Budget")
        out.append(dict(proof=cert,well_formed=valid,oppositions=accepted))
        print(r["depth"],r["status"],r["end"],valid,len(accepted),cert,flush=True)
    return out


def run():
    p = load("live265.json")
    check(p["inputs"])
    f = Frame()
    A = integer(f)
    h = digest(A.tobytes())
    bank = families()["active"]
    out = rebuild(p,bank,f,A)
    need(h==digest(A.tobytes()),"Restoration")
    return dict(trials=out,admissible=all(t["well_formed"] for t in out),
                groups=digest(encoded(bank)),size=len(bank))


if __name__=="__main__":
    write = mode()
    pins = {k:digest(lock(k)) for k in SRC}
    save("confirm265.json",encoded(dict(inputs=pins,**run())),write)
