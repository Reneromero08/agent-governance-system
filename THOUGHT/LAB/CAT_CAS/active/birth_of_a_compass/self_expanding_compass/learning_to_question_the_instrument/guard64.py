"""Combine Reader 22 on disagreement with Reader 64 on a clean path and its rival worlds.

FRAME: bridge
CONSTRUCTION INPUTS: synthetic question histories, inherited probe law, legal deck, unresolved worlds and unknown instrument order
VERIFICATION INPUTS: complete counterfactual trees, alternate frames, replays, costs, negative controls and rollback
CARRIER: catalytic_tape
REPRO: python -B run64.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, invent a way to disambiguate a change in evidence from a change in observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated phase probes of bit triples with shared angle and fixed but unknown pulse ordering
"""
from collections import Counter,defaultdict
from itertools import islice,product
import sys
import numpy as np
from source64 import require,hashes,digest,seal,fetch
from memory64 import history,load22
from cases64 import atlas,cases,present
from carrier64 import load
from planner64 import build
from run64 import files,READER
from stress64 import physical


def freeze():
    return dict(src=hashes("memory64.py","stress64.py","guard64.py","guard.md"),
                prior=files(),read22=history())


def branches(node,orientation=0,path=()):
    # Unfold the represented mirror branches separately. No world
    # is played in order to build a continuation.
    if len(node)==2:
        require(orientation and node[1],"ambiguous leaf")
        yield path,(node[0],node[1]*orientation)
        return
    j,mix,kids = node
    for r in range(4):
        setting = orientation
        if not setting and r%2:
            setting = 1 if r==1 else -1
        key = str((-r if setting<0 else r)%4)
        if key in kids:
            yield from branches(kids[key],setting,path+((j,tuple(mix),r),))


def possibilities(matrix,columns,path,table,c):
    states = np.ones(len(matrix),dtype=np.int8)
    for j,a,label in path:
        mismatch = matrix[:,columns[j,a]]!=label
        states = table[states,mismatch.astype(np.int8)]
        c["updates"] += len(states)
    clean = np.flatnonzero(states==1)
    require(len(clean)==1,"nominal certification")
    return int(clean[0]),np.flatnonzero(states==2)


def newcases():
    for index,case in islice(enumerate(cases()),1,13):
        yield index,case
    base = atlas(4)
    for i in range(16):
        W,deck,work = present(base,16,64048412+i)
        yield i,("fresh",W,deck,6,work)


def predict(W,deck,bank,ref):
    tasks = [(w,h) for w in W for h in (-1,1)]
    words = np.array([w for w,h in tasks])
    settings = np.array([h for w,h in tasks],dtype=np.int16)
    x = ((words[:,None,None]>>np.array(deck))&1).astype(np.int16)
    raw = (x@np.array(bank,dtype=np.int16).T).transpose(0,2,1).reshape(len(tasks),-1)
    return tasks,((raw-raw[:,ref,None])*settings[:,None])%4


def cover(matrix,target,rivals,columns,width,c,blind):
    if not len(rivals):
        return []
    # Matching rivals still need to be separated. Empty columns denote
    # single questions that rule out all rivals on the clean response.
    c["comparisons"] += len(columns)*len(rivals)
    keys = np.array(columns)
    same = matrix[np.ix_(rivals,keys)]==matrix[target,keys]
    if blind:
        c["pairs"] += 1
        return columns if not np.any(same[:,0]&same[:,1]) else None
    singles = np.flatnonzero(~same.any(axis=0))
    if len(singles):
        return [columns[int(singles[0])]]
    # Order has no effect on existence. Look at every legal second
    # mask until one pair covers the entire set of survivors.
    residue = keys%width
    for i in np.argsort(same.sum(axis=0),kind="stable"):
        good = (residue!=residue[i])&~same[same[:,i]].any(axis=0)
        c["pairs"] += len(columns)
        pairs = np.flatnonzero(good)
        if len(pairs):
            return [columns[int(i)],columns[int(pairs[0])]]
    return None


def continue_tree(tree,W,deck,word,code,arm):
    active = gains_for(code,arm)
    bank = [tuple(code["base"]),tuple(code["edit"])]
    bank.extend(a for a in active if a not in bank)
    width = len(deck)
    columns = {(q,a):i*width+q for i,a in enumerate(bank) for q in range(width)}
    probes = list(columns)
    tasks,matrix = predict(W,deck,bank,tree[0])
    require(len(tasks)==len(set(tasks))==768,"task list")
    c = Counter(formed=int(matrix.size),terms=int(matrix.size)*3)
    table = np.array(word["alphabet"],dtype=np.int8)
    plans = {}
    for path,leaf in branches(tree[2]["*"]):
        predicted,rivals = possibilities(matrix,columns,path,table,c)
        require(tasks[predicted]==leaf and leaf not in plans,"path hypothesis")
        used = {tree[0]}|{q for q,a,r in path}
        eligible = [q for q in range(width) if q not in used]
        options = [columns[q,a] for a in active for q in eligible]
        if arm=="first":
            options = [columns[eligible[0],active[0]],columns[eligible[1],active[1]]]
        c.update(nominal=1,rivals=len(rivals),offered=len(options))
        program = cover(matrix,predicted,rivals,options,width,c,arm=="first")
        if program is None:
            plans[leaf] = None
            c["withheld"] += 1
        else:
            qset = [probes[j][0] for j in program]
            require(len(set(qset))==len(program)<=2 and not used.intersection(qset),"repeat")
            plans[leaf] = [(probes[j][0],probes[j][1],int(matrix[predicted,j])) for j in program]
            c["length"+str(len(program))] += 1
    require(set(plans)==set(tasks),"coverage")
    return plans,dict(c)


def emit(tree,deck,w,h,sequence,where=-1,delta=0):
    # Scalar arithmetic independent of the matrix constructor and state machine.
    if sequence is None:
        return False,0
    def charge(j,a):
        return sum(v for v,i in zip(a,deck[j]) if w&(1<<i))
    first = 4*charge(tree[0],tree[1])+h
    for t,(q,a,expected) in enumerate(sequence):
        x = (4*charge(q,a)-first+4*delta*(t==where))%16
        if [1,3,7,5].index(min(x,16-x))!=expected:
            return False,t+1
    return True,len(sequence)


def verify(tree,W,deck,collection):
    scores = defaultdict(Counter)
    for w,h in product(W,(-1,1)):
        nominal,path = physical(tree,deck,w,h)
        require(nominal==(w,h),"base path")
        depth = len(path)+1
        for arm,plans in collection.items():
            c = scores[arm]
            checks = plans[nominal]
            ok,paid = emit(tree,deck,w,h,checks)
            require(ok==(checks is not None),"protected path")
            c.update(original=depth,clean=int(ok),additional=paid)
            c["max"] = max(c["max"],depth+paid)
            for j in range(paid):
                for shift in (1,2,3):
                    accept,probes = emit(tree,deck,w,h,checks,j,shift)
                    c.update(late=1,late_contacts=depth+probes,wrong=int(accept and nominal!=(w,h)))
                    require(not accept,"failed to detect check corruption")
        for j in range(1,depth):
            for shift in (1,2,3):
                candidate,used = physical(tree,deck,w,h,j,shift)
                for arm,plans in collection.items():
                    c = scores[arm]
                    ok,extra = emit(tree,deck,w,h,plans.get(candidate))
                    c.update(early=1,early_contacts=len(used)+1+extra,
                             early_passed=int(ok),wrong=int(ok and candidate!=(w,h)),
                             old_wrong=int(candidate is not None and candidate!=(w,h)))
    return scores


def gains_for(code,arm):
    base = tuple(code["base"])
    edit = tuple(code["edit"])
    if arm=="base":
        return [base]
    if arm=="wide":
        return [base,edit]+[p for p in product(range(1,4),repeat=3) if p not in (base,edit)]
    return [base,edit]


def study(mode):
    frozen = freeze()
    code,key = load()
    word = load22()
    report,source = fetch("results64")
    stress,record = fetch("stress64")
    require(key==READER==report["reader"] and report["sources"]==files()
            and source==stress["parent"] and stress["sources"]==hashes("stress64.py"),"lineage")
    totals = defaultdict(lambda:defaultdict(Counter))
    details = []
    for j,case in newcases():
        part,W,deck,d,cost = case
        tree,work = build(W,deck,d,code,"early",True)
        if part=="B4":
            row = report["rows"][j]
            require(row["public"]==digest(case) and row["arms"]["early"][:2]==[digest(tree),work],
                    "archived tree")
        entry = dict(case=digest(case),name=part,ordinal=j,plan=digest(tree),work=work,inputs=cost)
        if tree is not None:
            decisions = {}
            effort = {}
            for arm in ("first","base","two","wide"):
                decisions[arm],effort[arm] = continue_tree(tree,W,deck,word,code,arm)
            scores = verify(tree,W,deck,decisions)
            entry["receipts"] = {a:digest(sorted(p.items())) for a,p in decisions.items()}
            entry.update(scores=scores,effort=effort)
            for a,c in scores.items():
                acc = totals[part][a]
                acc.update({k:v for k,v in c.items() if k!="max"})
                acc["max"] = max(acc["max"],c["max"])
                acc.update(menus=1,full=int(c["clean"]==768))
                acc.update({"design_"+k:v for k,v in effort[a].items()})
            print(part,j,[c["clean"] for c in scores.values()],flush=True)
        else:
            print(part,j,"base refusal",flush=True)
        details.append(entry)
    require(frozen==freeze() and len(details)==28,"scope")
    for a,c in totals["B4"].items():
        require(c["old_wrong"]==stress["totals"]["early"]["false_joint"],"counterfactual")
    for label,group in totals.items():
        for arm,c in group.items():
            print(label,arm,{k:c[k] for k in ("full","clean","wrong","additional","max",
                                              "early","late","design_length1","design_length2")})
    seal("guards64",dict(stress=record,reader22=word,source=frozen,
                         records=details,totals=totals),mode)


if __name__=="__main__":
    mode = sys.argv[1]
    require(mode in ("record","check"),"mode")
    study(mode)
