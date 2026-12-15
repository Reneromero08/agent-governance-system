"""Retrospective reinterpretation of sealed prices. No new history job can be opened.

FRAME: bridge
CONSTRUCTION INPUTS: inherited reader and anonymous chronologies of paid signs and blanks
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run50.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, invent clocks from distances that contradict the inherited hypothesis family
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from collections import Counter,defaultdict
import sys
from blind50 import fetch,require,pin,HERE,seal,checksum,vote,transform,lineage,LONG,WINDOW
from run50 import worlds,NOVEL,N,FIRST,READER,files
from grade50 import score
from grow50 import GUARD
from books43 import historical,halves
from verify50 import scalar


def shorten(part,feature,atoms,edits):
    """No case labels or grades. Preserve all old releases and every unfinished audit."""
    pred,n,bill,flag = part["rows"]["learned"]
    info = part["notes"]["learned"]
    work = 1
    if pred or not info["promoted"] or info["used"]-info["early"]!=GUARD:
        return None,work
    width,sign = info["promoted"][-1][1:3]
    data = []
    trail = info["witness"]
    require(info["trace"]==checksum([trail,info["last"]]),"changed purchase")
    for t,a,s,f,ask,v,_ in trail:
        x = transform((vote(a,s),(a,1024+s,2048+f)),edits)
        for site,fee,mult in atoms:
            if not x and (s,f)==(site,fee):
                x = mult*(2*a-33)
        if not x:
            x = v*feature[2]
        if x:
            data.append((t,x))
        work += 4+len(edits)+3*len(atoms)
    proposals = []
    for d in range(1,width//2+1):
        work += 1
        if width%d or d>len(data):
            continue
        for p in (1,-1):
            work += 2
            if p**(width//d%2)!=sign:
                continue
            seen = scalar(data,d,p)
            work += 4*len(data)
            if seen is not None and len(seen)==d:
                c = [seen[t%d]*p**(t//d%2) for t in range(WINDOW-1,WINDOW-1+d)]
                proposals.append([p,c])
                work += 3*d
    if not proposals:
        return None,work
    futures = {tuple(c[t%len(c)]*p**(t//len(c)%2) for t in range(1,129)) for p,c in proposals}
    work += len(proposals)*3*128
    return (proposals[0] if len(futures)==1 else None),work


def measure(mode):
    bank,sha = fetch("predict50")
    report,tag = fetch("results50")
    require(sha==report["source"] and bank["reader"]==READER and bank["inputs"]==files(),"provenance")
    feature,(atoms,_),_,params = lineage()
    archive = []
    for bag in bank["archive"]:
        archive.append({name:shorten(part,feature,atoms,params[0][1][0][1:])
                        for name,part in bag.items()})
    # Only now open any evaluation material. This diagnostic follows prior grading.
    totals = defaultdict(Counter)
    code,rule,*_ = historical()
    fixes = []
    for i,actions in enumerate(archive):
        seed = FIRST+10*i
        sides = dict(worlds(seed))
        future = None
        for k,(table,cost) in actions.items():
            row = Counter(operations=cost,n=1)
            if table:
                if not future:
                    future = halves(seed+2,128,code,rule)
                part = bank["archive"][i][k]
                original = part["rows"]["learned"]
                require(not original[0],"replaced an answer")
                old = score(part,sides[k],future,code,rule)["learned"]
                new = [table,original[1],original[2]+cost,1]
                alternate = dict(part,rows=dict(part["rows"],learned=new))
                r = score(alternate,sides[k],future,code,rule)["learned"]
                require(old["paid"]==r["paid"],"price drift")
                row.update(gain=r["verified"],wrong=r["wrong"],followup_saved=old["cost"]-r["cost"])
                fixes.append([i,k,part["notes"]["learned"]["promoted"][-1][1],len(table[1]),
                              r["verified"],r["wrong"]])
            for scope in (k,"all")+(("novel",) if k in NOVEL else ()):
                totals[scope].update(row)
    require(totals["all"]["n"]==14*N,"coverage")
    print("repricing",[(k,dict(totals[k])) for k in ("all","outside","novel",*NOVEL)])
    seal("fixed50",dict(prediction=sha,grades=tag,totals=totals,actions=archive,fixes=fixes,
                        code=pin(HERE/"fixed50.py")),mode)


if __name__=="__main__":
    measure(sys.argv[1])
