"""Check all scores by direct vector differences, then ablate the lowest mode.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh audit242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 forecast a gas ambiguity using a limited wave observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: prospective angular experiment on numerical Picard candidates
OFF-FRAME: distinguish a possible collision on supplied scalar measurements
"""
from hashlib import sha256
from statistics import median
import numpy as np
from bound235 import load,pins
from peel227 import need,save,encoded,mode

SRC = ("audit242.py","bound235.py","peel227.py","modes242.json","sample242.json",
       "forecast242.json","screen242.json","grade242.json")


def triples(n,split):
    # Blocks in lexicographic order, independent of forecast242.triples.
    i,j,k = [],[],[]
    for first in range(split or n):
        for second in range(first+1,n):
            lo = max(split,second+1)
            i.extend([first]*(n-lo))
            j.extend([second]*(n-lo))
            k.extend(range(lo,n))
    return np.array((i,j,k),dtype=np.int32)


def direct(v,t,absolute=False):
    a,b,c = t
    if v.ndim==1:
        table = abs(v[:,None]-v)
    else:
        need(np.max(abs(v))<10**8 and v.shape[1]<=4,"Integer safety")
        table = ((v[:,None]-v)**2).sum(axis=2)
        if absolute:
            table = np.minimum(table,((v[:,None]+v)**2).sum(axis=2))
    return np.sort(np.stack([table[a,b],table[b,c],table[a,c]],axis=1),axis=1)[:,1]


def describe(scores,fires,frozen=None):
    def digest(x):
        return sha256(np.asarray(x,dtype="<i8").tobytes()).hexdigest()
    if frozen is not None:
        need(digest(scores)==frozen["digest"],"Changed scores")
    s = np.sort(scores)
    prices = {}
    for b in (1000,100):
        k = 1+(len(s)-1)//b
        threshold = int(s[k-1])
        ids = np.where(scores<=threshold)[0]
        hits = len(fires.intersection(ids))
        prices[str(b)] = [len(ids),hits,len(ids)-hits,len(fires)-hits]
        if frozen is not None:
            need(dict(ids=digest(ids),limit=k,warn=len(ids),cut=threshold)==frozen["budget"][str(b)],
                 "Changed warning set")
    positive = {str(i):[int(scores[i]),1+int(s.searchsorted(scores[i])),
                        int(s.searchsorted(scores[i],"right"))] for i in fires}
    return dict(prices=prices,positive=positive,all_cost=max((a[2] for a in positive.values()),default=None))


def signal(rows):
    return np.array([w for v in rows for w in (v,[-x for x in v])],dtype=np.int64)


def run(write):
    packet = load("sample242.json")
    modes = load("modes242.json")
    need([r["seed"] for r in modes["rows"]]==[r["seed"] for r in packet["rows"]] and
         packet["heights"]==modes["heights"],"Wave order")
    grade = load("grade242.json")["results"]
    screen = load("screen242.json")["results"]
    alarms = load("forecast242.json")["panels"]
    result = {}
    for g,n,split in (("new",66,0),("mixed",152,86)):
        t = triples(n,split)
        obs = packet["rows"][-(n//2):]
        parts = modes["rows"][-(n//2):]
        raw = {"spectral":np.repeat([int(r["seed"].replace(".","")) for r in obs],2)}
        for j,d in enumerate(packet["heights"]):
            for kind in ("amp","unit","one"):
                raw[kind+str(d)] = signal([r["values"][kind][j] for r in obs])
        for name in (g,g+"_stress"):
            r = screen[name]
            fires = set(r["buys"])
            need(len(t[0])==r["n"] and set(map(int,r["details"]))==fires and
                 all(t[:,i].tolist()==r["details"][str(i)]["triple"] for i in fires),"Alarm index")
            arms = grade[name]["arms"]
            verified = set()
            for key,v in raw.items():
                for s in ([""] if key=="spectral" else ["+","|"]):
                    label = key+s
                    a = direct(v,t,s=="|")
                    need(describe(a,fires,alarms[g][label])==arms[label],"Independent grading")
                    verified.add(label)
            need(len(verified)==31 and set(arms)==verified==set(alarms[g]),"Missing rules")
            # Count the signed and projective calls at the same signed threshold.
            diagnostics = {}
            for j,d in enumerate(packet["heights"]):
                tag = "amp"+str(d)
                cutoff = alarms[g][tag+"+"]["budget"]["1000"]["cut"]
                full = direct(raw[tag],t)
                ids = set(np.flatnonzero(full<=cutoff))
                projective = set(np.flatnonzero(direct(raw[tag],t,True)<=cutoff))
                need(ids<=projective,"Relaxation")
                stats = dict(equal_cut=[len(ids),len(ids & fires),len(projective),len(projective & fires)])
                for k in ("low","rest"):
                    v = signal([r[k][j] for r in parts])
                    x = direct(v,t)
                    summary = describe(x,fires)
                    summary["changed_at_equal_cut"] = len(ids.symmetric_difference(np.flatnonzero(x<=cutoff)))
                    stats[k] = summary
                diagnostics[str(d)] = stats
            print(name,len(fires),"calibrated vs projective at same cut",diagnostics["14"]["equal_cut"],
                  "lowest only",diagnostics["14"]["low"]["prices"]["1000"],
                  "remaining",diagnostics["14"]["rest"]["prices"]["1000"],flush=True)
            result[name] = dict(diagnostics=diagnostics,verified=len(verified))
    profiles = {}
    for j,d in enumerate(packet["heights"]):
        share = [float(r["share"][j]) for r in modes["rows"]]
        relative = [float(r["relative"][j]) for r in modes["rows"]]
        profiles[str(d)] = dict(median_share=format(median(share),".13f"),
                                max_residual=format(max(relative),".12e"))
    save("audit242.json",encoded(dict(inputs=pins(*SRC),profiles=profiles,results=result)),write)


if __name__=="__main__":
    run(mode())
