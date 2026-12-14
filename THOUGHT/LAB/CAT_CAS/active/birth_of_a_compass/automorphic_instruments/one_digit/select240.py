"""Retrospective replay buying the second probe only at a possible parity collision.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh select240.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict hidden link failures from a separate wave representation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: forecast ambiguity in shuffled split-prime measurements
OFF-FRAME: tests a supplied instrument and supplied angular readings
"""

from hashlib import sha256
from flint import ctx

from bound235 import load,pins
from forecast240 import PLAN,OPTIONS,T
from gas240 import MENU
from match240 import sets,prepare
from pairs239 import raw
from peel227 import HERE,need,digest,mode,save,encoded
from pilot238 import compact
from read239 import study,P,truth,byrank

SRC = ("select240.py",PLAN,"extend240.json","match240.json","gas240.json","read239.py",
       "gas240.py","forecast240.py","match240.py","low_wave239.json","high_wave239.json",
       "pairs239.py","pilot238.py","panel234.py","bound235.json","bound236.json")


def alphabet(i,u):
    q = [P[u][j] for j in P[i]]
    return sum(q[a]>q[b] for a,b in ((0,1),(0,2),(1,2)))%2,u


def evaluate(b,paid):
    # No seed, source ranks, identity, reference intervals or other probe.
    _,_,r = study(b,paid,OPTIONS)
    need(r["direction"]==1,"Unresolved relative sign")
    bins = {}
    for i,seq in r["links"]:
        for word in seq:
            bins.setdefault(alphabet(i,word[0]),set()).add(i)
    need(bins,"Empty history")
    return bins


def describe(bins):
    return [[list(msg),sorted(v)] for msg,v in sorted(bins.items())]


def replay(group,pool,seed,stress):
    checksum = sha256()
    count,early,correct = 0,0,0
    flags = []
    for idx,t in enumerate(sets(group)):
        tag = group+str(idx)
        # Mask probes 0,5. Leave 6 absent until requested. Probe numbers locate the slices.
        masked = [pool[i][:16]+[0]*4+pool[i][20:22] for i in t]
        b,paid = prepare(masked,tag,seed,(7,),stress)
        small = evaluate(b,paid)
        final = small
        if any(len(v)>1 for v in small.values()):
            extended = [u+pool[i][22:24] for u,i in zip(masked,t,strict=True)]
            base,more = prepare(extended,tag,seed,(7,6),stress)
            need(base==b and more[:1]==paid,"Changed prefix")
            final = evaluate(base,more)
            need(all(v<=small[k] for k,v in final.items()),"Added an incompatible link")
            flags.append(dict(index=idx,triple=t,before=describe(small),after=describe(final)))
        # The recorder message refers only to 7. Open it after choosing and evaluating the arm.
        i,_,sent = truth(seed,tag,b,paid)
        p = byrank(b,i)
        w = alphabet(p,sent[0])
        need(p in final[w],"Lost true association")
        count += 1
        early += small[w]=={p}
        correct += all(len(v)==1 for v in final.values())
        checksum.update(compact([describe(small),describe(final),w,p]))
    print(group,stress,count,len(flags),correct,early,flush=True)
    return dict(n=count,flags=flags,guaranteed=correct,actual_first=early,
                probes=count+len(flags),digest=checksum.hexdigest())


def run(write):
    ctx.threads,ctx.prec = 1,192
    need(MENU==(0,5,7,6) and T==10**12,"Unexpected layout")
    seed = digest((HERE/PLAN).read_bytes())
    new = load("gas240.json")["lifts"]
    ext = load("extend240.json")
    old = [a+b for a,b in zip(raw(),ext["extra"],strict=True)]
    groups = {"new":replay("new",new,seed,False),"stress":replay("new",new,seed,True),
              "mixed":replay("mix",old+new,seed,False)}
    # Only now compare with the frozen scan.
    for k,v in groups.items():
        earlier = (ext if k=="mixed" else load("match240.json"))["records"]
        ref = earlier["single_stress" if k=="stress" else "single"]
        need([v["n"]-len(v["flags"]),v["actual_first"]]==ref["scores"]["split"] and
             sorted(int(j) for j,r in ref["ambiguous"].items() if "split" in r["failures"])
             ==[r["index"] for r in v["flags"]],"Prefix replay")
        need(v["guaranteed"]==v["n"],"Unresolved after both probes")
    save("select240.json",encoded(dict(inputs=pins(*SRC),groups=groups)),write)


if __name__=="__main__":
    run(mode())
