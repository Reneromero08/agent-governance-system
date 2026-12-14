"""Keep the complete search intact and choose an order only for a single unfinished batch.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn what makes a partial search informative and use that model to change the search order
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite search orders in a binary measurement language
"""
from math import comb
from random import Random
from rank_orders import order,check
from counting import learn,pick
from cursors import LIMIT,SLOTS,choose,apply,combine,circuit,represent
from reuse import schedule,try_layer,new_search,execute

ARMS = ("parent","learned","constant","shuffle","reverse","left_only","right_only")


def start(r,language,cursor):
    expr,period,models,join = language
    previous = choose(r,models,join,"learned",0)
    p = schedule(r,join,cursor,previous,LIMIT,SLOTS,"learned")
    if p is None:
        return None,None,execute(r,previous,join)
    log = []
    peak = visits = 0
    for op in p["operations"]:
        price,a,b = op
        if (a,b)==(2,3) and price>LIMIT-visits:
            m = len(r.responses)
            x,y = comb(m,2),comb(m,3)
            length = LIMIT-visits-SLOTS
            if x>SLOTS and 0<length<y:
                check(len(log)==4 and p["reach"]==4 and r.incumbent.bit_count()>=6,
                      "Missing lower exclusions")
                return p,dict(shape=[x,y,SLOTS,length],prefix=visits,log=log),None
        count,mem,rounds,answer = try_layer(r,join,cursor,SLOTS,LIMIT-visits,op,"learned")
        log.append([count,rounds,mem])
        visits += count
        peak = max(peak,mem)
        if answer is not None or count<price:
            break
    else:
        check(p["reach"]==r.incumbent.bit_count(),"Missed upper bound")
        answer = r.incumbent
    return p,None,dict(mask=answer,visits=visits,peak=peak,log=log)


def probe(r,join,state,pair,salt=0):
    x,y,i,j = state["shape"]
    A,t = r.responses,r.target
    m = len(A)
    width = max(a.bit_length() for a in A)
    index = {}
    for a,b in order(m,2,pair[0],i,salt):
        index.setdefault(A[a]^A[b],(1<<a)|(1<<b))
    hit = None
    for seen,(d,e,f) in enumerate(order(m,3,pair[1],j,salt^0x7f4a7c15),1):
        key = apply(join[0],t,A[d]^A[e]^A[f],width)
        if key in index:
            hit = apply(join[1],index[key],(1<<d)|(1<<e)|(1<<f),m)
            check(hit.bit_count()==5 and combine(A,hit)==t,"Bad terminal hit")
            break
    total = state["prefix"]+i+seen
    check(total<=LIMIT and (hit is not None or total==LIMIT),"Lost work")
    return dict(mask=hit,visits=total,peak=i,log=state["log"]+[[i+seen,1,i]])


def inherited(r,language,cursor,p):
    if p is None:
        return execute(r,choose(r,*language[2:],"learned",0),language[-1])
    return new_search(r,language[-1],cursor,p,LIMIT,SLOTS,"learned")


def diagnose(language,cursor):
    trace = []
    for n in range(24):
        problem,_ = circuit(10261001+n,112+n%5,56,5)
        r = represent(problem,*language[:2])
        p,state,done = start(r,language,cursor)
        original = inherited(r,language,cursor,p)
        trace.append(dict(n=n,visits=original["visits"],solved=bool(original["mask"])))
        if not state or original["mask"]:
            continue
        x,y,i,j = state["shape"]
        check(probe(r,language[-1],state,[0,0])==original,"Baseline drift")
        op = p["operations"][4]
        used,peak,_,hit = try_layer(r,language[-1],cursor,SLOTS,op[0],op,"learned")
        trace[-1].update(extended=bool(hit),extra=used,peak=peak)
        if hit:
            return problem,dict(a=2,b=3,slots=i,unread=y-j,usual=False,extended=True,x=x,y=y),trace
    raise ValueError("No observable price contrast")


def explore(language,cursor):
    witness,contrast,trace = diagnose(language,cursor)
    learned = learn(contrast)
    attempts = []
    for i in range(32):
        if i==0:
            problem = witness
        else:
            problem,_ = circuit(3166001+i,98+i%27,48+i%10,5)
        r = represent(problem,*language[:2])
        p,state,done = start(r,language,cursor)
        was = inherited(r,language,cursor,p)
        if state:
            pair = pick(learned["code"],*state["shape"])
            new = probe(r,language[-1],state,pair)
        else:
            check(was==done,"Unchanged routine drifted")
            new = done
        attempts.append(dict(before=was,after=new))
        if new["mask"] and not was["mask"]:
            family = dict(initial=r.incumbent,moves=r.moves,responses=r.responses,target=r.target)
            return dict(witness=witness,contrast=contrast,history=trace,learned=learned,
                        attempts=attempts,problem=problem,family=family)
    raise ValueError("No fresh repair")


def evaluate(problem,language,cursor,program,salt):
    r = represent(problem,*language[:2])
    p,state,done = start(r,language,cursor)
    base = inherited(r,language,cursor,p)
    if state:
        policy,constant = program
        a,b = pick(policy,*state["shape"])
        orders = dict(parent=[0,0],learned=[a,b],constant=pick(constant,*state["shape"]),
                      shuffle=[8,8],reverse=[0,1],left_only=[a,0],right_only=[0,b])
        cache = {(0,0):base}
        arms = {}
        for label,pair in orders.items():
            key = tuple(pair)
            if key not in cache:
                cache[key] = probe(r,language[-1],state,pair,salt)
            arms[label] = cache[key]
        check(probe(r,language[-1],state,[0,0])==base,"Inherited order mismatch")
    else:
        check(base==done,"Changed an earlier choice")
        arms = dict.fromkeys(ARMS,base)
        orders = None
    return dict(initial=r.incumbent,moves=r.moves,responses=r.responses,target=r.target,
                dimensions=r.dimensions,plan=p,state=state,orders=orders,arms=arms)
