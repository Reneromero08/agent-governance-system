"""Hold the signed measurements fixed and reopen the choice of first contact.

FRAME: bridge
CONSTRUCTION INPUTS: inherited machine, synthetic paired experiments, public unresolved signatures and legal triples
VERIFICATION INPUTS: fresh menus, proofs of collision, every physical fault, matched changes, intervention costs and rollback
CARRIER: catalytic_tape
REPRO: python -B run66.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, acquire a rule for choosing what to change after a failed attempt
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed phase readings with one fault and reordered connections
"""
from collections import Counter,defaultdict
from hashlib import sha256
from random import Random
from types import FunctionType
import subprocess
import sys
import numpy as np
from source66 import fetch,require,digest,seal,hashes
from run66 import files,READER
from carrier66 import load
from cases66 import panels,families
from control66 import matrix,SCALE
from geometry66 import sites,detect
from plan65 import prepare
from school65 import weight
from school66 import need
from replay65 import alphabet,replay
import search66 as base

PRIOR = "bd301f43ec04f387ff5f4bf75ca4ed0639bbde4ba05d2feb7b0eda38d81699f1"


def extension():
    raw = base.extension()
    step = b"int a=get<3>(best);"
    require(raw.count(step)==1,"choice drift")
    return raw.replace(step,b"""int a=get<3>(best);
        int requested;
        if(!(cin>>requested) || requested < -1 || requested>=n) throw 1;
        if(requested>=0) a=requested;""")


compile_engine = FunctionType(base.compile_engine.__code__,
                              dict(base.compile_engine.__globals__,extension=extension))


def trial(exe,payload,m,n,k,rank,law,ref,alpha):
    prices = [weight(rank,4,t) for t in range(k)]
    budget = 3*m*(4+3*k)
    header = [m,n,k,3,0,0,rank[-1],1,budget]+prices
    pairs = [need(law,i,j) for i,j in ((1,1),(1,2),(2,2))]
    obs = pairs+[int(alpha is not None)]+([1]*m if alpha is None else alpha)+[ref]
    def line(x):
        return (" ".join(map(str,x))+"\n").encode()
    data = line(header)+payload+line(obs)
    p = subprocess.run([str(exe)],input=data,capture_output=True,check=True)
    first,rest = p.stdout.split(b"\n",1)
    z = dict(zip(base.FIELDS,map(int,first.split()),strict=True))
    require((ref<0 or ref==z["ref"]) and z["root"]==z["ok"]==int(z["nodes"]>0)
            and z["visits"]<=budget and z["tried"]==z["nodes"]+z["discarded"],"execution")
    tree = np.zeros((1+z["nodes"],5),dtype=np.int32)
    if rest:
        tree[1:] = np.fromstring(rest,sep=" ",dtype=np.int32).reshape(z["nodes"],5)
    dead,exposed,*loss = map(int,p.stderr.split())
    require(len(loss)==m and min(loss)>=0,"ledger")
    z.update(dead=dead,exposed=exposed,extra=z["labels"]*int(alpha is not None),
             anchor_scores=m*n,relative=2*m*n,bytes_in=len(data),bytes_out=len(p.stdout)+len(p.stderr))
    return z,tree,sha256(p.stdout).hexdigest(),loss


def choose(raw,origin,loss,seed):
    # A new point of reference should disagree with the first one
    # on the competing messages that drove the most failed branches.
    rng = Random(seed)
    a = base.boost(loss,SCALE)
    blind = [1]*len(a)
    shuffled = a[:]
    rng.shuffle(shuffled)
    delta = (raw-raw[:,origin:origin+1])%4
    available = [j for j in range(raw.shape[1]) if j!=origin]
    def pick(views,weights):
        def score(j):
            buckets = np.bincount(views[:,j],weights=weights,minlength=4).astype(np.int64)
            return int(buckets@buckets),int(max(buckets)),j
        return min(available,key=score)
    angle = pick(delta,a)
    return dict(direction=(angle,None),uniform=(pick(delta,blind),None),
                scrambled=(pick(delta,shuffled),None),absolute=(pick(raw,a),None),
                alternate=(pick(raw,blind),None),random=(rng.choice(available),None),
                combined=(angle,a),weights=(origin,a))


def experiment(W,D,k,code,rank,law,lut,exe,paired):
    initial = digest([W,D,k])
    m,n = 2*len(W),len(D)
    seed = int(initial,16)
    buf = prepare(W,D,code)
    bits = sites(W,D)
    raw = (bits[:,np.asarray(D)]@np.asarray(code["base"],dtype=np.int8))%4
    scan = Counter()
    bad = detect(bits,D,matrix(code),law,scan)
    ledger = {}
    losses = {}

    def plan(ref,alpha=None):
        key = digest([ref,alpha])
        if key not in ledger:
            z,tree,tag,loss = trial(exe,buf,m,n,k,rank,law,ref,alpha)
            outcome = replay(lut,W,D,k,z["ref"],tree,0,"full") if z["ok"] else {}
            ledger[key] = dict(work=z,plan=tag,outcome=outcome,weights=digest(alpha),loss=digest(loss))
            losses[key] = loss
        return key

    def path(start):
        q = ledger[start]["work"]
        if q["ok"] or bad or m*(4+3*k)>4**k:
            return dict(first=start,arms={},scores=0)
        # No other reference outcome, successful or otherwise, goes to choose.
        options = choose(raw,q["ref"],losses[start],seed^q["ref"])
        arms = {arm:plan(*x) for arm,x in options.items()}
        return dict(first=start,arms=arms,scores=5*m*(n-1))

    first = plan(-1)
    orig = path(first)
    extra = None
    if paired:
        j = ledger[first]["work"]["ref"]
        alt = Random(seed+668).choice([v for v in range(n) if v!=j])
        extra = path(plan(alt))
    require(digest([W,D,k])==initial,"input drift")
    return dict(public=initial,m=m,n=n,k=k,ordinary=orig,random=extra,
                ledger=ledger,scan=scan,bad=bad,raw=2*m*n)


def cohort(source):
    for i,(group,W,D,k,_,_) in enumerate(panels()):
        row = source["rows"][i]
        if group=="sparse" and row["decision"]=="search":
            yield "seen",i,W,D,k,row
    graph = families.topology()
    for n in (20,21):
        for j in range(32):
            _,W,D,_,_,_ = families.sparse(graph,n,11,6,66810000+n*100+j,66850000+n*100+j)
            yield "fresh",n*100+j,W,D,6,None


def run(mode):
    prior,key = fetch("results66")
    require(key==PRIOR and prior["sources"]==files(),"original freeze")
    code,rank,law,key = load()
    require(key==READER,"image")
    lock = hashes("origin66.py","origin.md")
    exe = compile_engine()
    lut,_ = alphabet()
    table = defaultdict(Counter)
    records = []
    for group,i,W,D,k,reference in cohort(prior):
        row = experiment(W,D,k,code,rank,law,lut,exe,group=="fresh")
        if reference:
            for new,old in [(row["ordinary"]["first"],reference["first"]),
                            (row["ordinary"]["arms"]["weights"],reference["arms"]["self"])]:
                require(row["ledger"][new]["plan"]==reference["plans"][old]["plan"],"drift")
        row.update(panel=group,index=i)
        for kind in ("ordinary","random"):
            path = row[kind]
            if path is None:
                continue
            totals = table[group+"_"+kind]
            totals.update(cases=1,initial=row["ledger"][path["first"]]["work"]["ok"],
                          retries=int(bool(path["arms"])))
            totals.update({a:row["ledger"][b]["work"]["ok"] for a,b in path["arms"].items()})
        records.append(row)
        if len(records)%20==0:
            print(len(records),group,i,flush=True)
    require(len(records)==97 and table["seen_ordinary"]["retries"]==33 and
            lock==hashes("origin66.py","origin.md"),"cohort")
    print(dict(table),flush=True)
    seal("origin66",dict(original=PRIOR,reader=key,source=lock,engine=sha256(extension()).hexdigest(),
                         rows=records,totals=table),mode)


if __name__=="__main__":
    run(sys.argv[1])
