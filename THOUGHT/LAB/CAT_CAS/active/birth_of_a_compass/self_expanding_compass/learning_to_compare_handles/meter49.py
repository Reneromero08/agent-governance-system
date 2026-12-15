"""Meter relational access separately from the buying strategy.

FRAME: bridge
CONSTRUCTION INPUTS: inherited reader, charged comparisons and forced signs on paid histories
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run49.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn a measurement for the holes in the inherited sensor
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from types import FunctionType
from pathlib import Path
from functools import lru_cache
from bridge49 import require,pin,vote,transform,checksum,paid,read
from buyer48 import play,WINDOW
from instrument48 import metered
from acquire47 import context,audit
from adversary48 import worst
import compass_reader48_zero_warmup_minimax_calendar as neon

PEER = "8dcbf98861e8fefd479a987c4f5c2632dede380f80d16f675893ae96e2edb4b8"
CAPS = dict(active=256,parent=256,manual=256,placebo=256,neon=256,combined=256,
            guard=256,tiny=102,small=160,longer=384,r47=640)


@lru_cache(None)
def calendar(n):
    require(pin(Path(neon.__file__))==PEER,"changed calendar source")
    choices = neon.build_neon_minimax_calendar(n)
    require([t for t,a in choices]==list(range(n)) and
            all(a in (16,17) for t,a in choices),"calendar shape")
    return tuple(a for t,a in choices),worst(choices)[0]


def planned(cap,cut):
    # Substitute only the opening function in a private environment.
    # With empty masks, play charges one lookup, then uses the old buyer.
    arms,_ = calendar(cap-cut-1)
    def opening(j,_):
        return arms[j%len(arms)]
    return FunctionType(play.__code__,dict(play.__globals__,opening=opening))


def policy(learner,params,cap,probe,alternative,tail,sense,terminal):
    atoms,(threshold,delay,check,masks) = learner
    edits = params[0][1][0][1:]
    trail,added = [],[]
    def observe(t,a):
        require(0<=t<WINDOW-1 and a in (16,17) and (not trail or t>trail[-1][0]),"unpaid tick")
        s,f = sense(t,a,None)
        x = transform((vote(a,s),(a,1024+s,2048+f)),edits)
        for site,fee,rel in atoms:
            if not x and (s,f)==(site,fee):
                x = rel*(2*a-33)
        tests = value = asked = 0
        if probe and not x:
            asked = 1
            value,tests = sense(t,a,probe[:2])
            require(value in (-1,0,1) and tests in (0,2),"bad probe return")
            x = value*probe[2]
            if x:
                added.append([t,x])
        trail.append((t,a,s,f,asked,value,tests))
        return x
    audit_size = tail or check
    buyer = planned(cap,audit_size) if alternative else play
    plan = [threshold,delay,audit_size,[] if alternative else masks]
    pred,info = buyer(plan,params[2],observe,cap,"compiled",0)
    n = len(trail)
    require(n==info["used"] and 0<n<cap,"bad accounting")
    last = terminal(trail[-1][1])
    tests = sum(r[6] for r in trail)
    probes = sum(r[4] for r in trail)
    work = dict(info["work"],contrast=4*probes,handle_reads=2*tests,equalities=tests)
    # Lookup, test bounds, subtract and multiply. Two handle reads per equality.
    if alternative:
        work["wrap"] = info["opening"]
    charge = sum(work.values())+sum(r[3] for r in trail)+last+n
    charge += sum(a[1]!=b[1] for a,b in zip(trail,trail[1:]))
    charge += (1+len(edits)+3*len(atoms))*n
    row = [pred,n+1,charge,int(bool(pred))]
    details = dict(info,work=work,trace=checksum([trail,last]),new=added,probes=probes)
    return row,details,trail,last


def replay(trail,last,*args):
    sparse = {(t,a,None):(s,f) for t,a,s,f,_,_,_ in trail}
    probe = args[3]
    for t,a,_,_,asked,x,c in trail:
        if asked:
            sparse[t,a,probe[:2]] = (x,c)
    tail = {trail[-1][1]:last}
    def take(t,a,index):
        return sparse.pop((t,a,index))
    answer = policy(*args,take,tail.pop)
    require(not sparse and not tail,"unused receipt")
    return answer


def compare(jobs,book,code,rule,feature,learner,plan,params,exposed=False):
    # Solver cache belongs to the simulator. Every policy pays independently.
    @lru_cache(None)
    def request(t,a):
        s,f = book[t][3][a],book[t][2][a]
        return paid(jobs[t],a,s,f,code,rule)
    def sense(t,a,index):
        if index is None:
            return book[t][3][a],book[t][2][a]
        return read(request(t,a),index)
    rows,notes = {},{}
    if not exposed:
        row,ack = audit(book,context(book,params),params[2],plan,"target")
        rows["r47"],notes["r47"] = row,dict(trace=ack["trace"])
    for name,probe,other,tail in (
            ("active",feature,False,0),("parent",None,False,0),("neon",None,True,0),
            ("combined",feature,True,0),("guard",feature,False,32),
            ("manual",(0,1,-1),False,0),("placebo",(1,2,-1),False,0),
            ("tiny",feature,False,0),("small",feature,False,0),("longer",feature,False,0)):
        if exposed and name not in ("active","parent","neon","combined","guard"):
            continue
        args = learner,params,CAPS[name],probe,other,tail
        result = policy(*args,sense,lambda a:book[-1][2][a])
        row,note,trail,last = result
        require(result==replay(trail,last,*args),"replay changed with only purchased readings")
        if name=="parent":
            prior,meta = metered(book,*learner,params,256,"compiled",0)
            require(row==prior and checksum([[r[:4] for r in trail],last])==meta["trace"],
                    "retention failure")
        if name=="active":
            # Signs are included for the independent completion audit.
            note["witness"] = [list(r) for r in trail]
            note["last"] = last
        rows[name],notes[name] = row,note
    request.cache_clear()
    return dict(rows=rows,notes=notes)
