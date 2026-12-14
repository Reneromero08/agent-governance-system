"""Retrospective packet control. Charge the binding channel separately.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh parity238.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose a third prime probe before seeing its reply
BRANCH_STATUS: OPEN
OFF_MOONSHOT: forecast frame and association recovery on Gaussian prime contrasts
OFF-FRAME: tests a supplied instrument and supplied angular readings
"""

from collections import Counter
from flint import ctx
from ask238 import prefix_only
from bound235 import load,pins
from grade238 import identity
from pilot238 import prefix
from predict238 import P,components,mask,decode,ticks,forecast
from review238 import band
from peel227 import mode,need,save,encoded

SRC = ("pilot238.json","grade238.json","bank238.json","parity238.py","predict238.py",
       "review238.py","ask238.py","grade238.py","bound235.json","bound236.json")


def odd(p):
    return sum(x>y for i,x in enumerate(p) for y in p[i+1:])%2


def parity_support(worlds,paid,ds,slot):
    j,z = paid[slot]
    checks = [band(ds[j],v) for v in z]
    classes = [set(),set()]
    for key,rows in worlds:
        for p in P:
            if all(r[1][slot]==checks[t] for r,t in zip(rows,p)):
                bit = odd(p)^odd(P[key[1]])
                classes[bit].add(key)
    return [mask(v) if v else [0,0] for v in classes]


def decide(m,task):
    return decode(m,task) if any(m) else 0


def run(write):
    ctx.threads,ctx.prec = 1,192
    pilot,bank = load("pilot238.json"),load("bank238.json")["bank"]
    readers,ds = load("bound235.json")["readers"],load("bound236.json")["options"]
    out,checks = {},[]
    for k,group in pilot["rows"].items():
        task = "link" if k=="picard" else "sign"
        ids = [identity(k,i)[1] for i in range(len(group))]
        out[k] = {}
        for name,plans in pilot["calls"][k].items():
            stats = [Counter() for _ in range(2)]
            for i,(h,row) in enumerate(zip(plans,group,strict=True)):
                if "menu" not in h:
                    continue
                b,paid = prefix_only(row,readers,ds,prefix(k),name=="stress",False)
                worlds = list(components(b,paid,ds))
                for n,(j,z) in enumerate(paid):
                    classes = parity_support(worlds,paid,ds,n)
                    labels = [decide(r,task) for r in classes]
                    bit = odd(ids[i]("y"))^odd(ids[i]("z"+str(j)))
                    ref = (identity(k,i)[0] if task=="sign" else
                           P.index(tuple(ids[i]("y").index(x) for x in ids[i]("x")))+1)
                    need(any(classes[bit]) and labels[bit] in (0,ref),"Wrong parity")
                    stats[n].update(ask=1,forced=int(all(labels) and labels[0]!=labels[1]),
                                    resolved=int(bool(labels[bit])),
                                    wrong_if_flipped=int(labels[1-bit] not in (0,ref)))
                if task=="link":
                    j,r,_ = h["address"]
                    vals = bank[k][i][h["menu"].index(j)]
                    which = ids[i]("z"+str(j)).index(ids[i]("y")[r])
                    actual = ticks(vals,ds[j],False)[which]
                    record = []
                    for key,rows in worlds:
                        l,u = forecast(rows,ds[j])[P[key[1]].index(r)]
                        need(l>0 or u<0,"Zero crossing")
                        record.append((key[1]+1,l,u))
                    classes = set((lab,l>0) for lab,l,u in record)
                    need(len(classes)==2 and len({b for a,b in classes})==2 and
                         len({a for a,b in classes})==2 and (ref,actual>0) in classes,"Sign")
                    checks.append(dict(index=i,setting=j,packet=r,actual=actual,options=record))
            out[k][name] = [dict(c) for c in stats]
            print(k,name,out[k][name],flush=True)
    save("parity238.json",encoded(dict(inputs=pins(*SRC),stats=out,signs=checks)),write)


if __name__=="__main__":
    run(mode())
