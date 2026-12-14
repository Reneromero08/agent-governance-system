"""Use only the stopping point of an actual job to revise the next instruction.

FRAME: bridge
CONSTRUCTION INPUTS: past halt sites, current method and paid trial traces on practice
VERIFICATION INPUTS: result-blind replay, all rival costs and matched reset controls
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which changes to a verified observation repay their cost
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, composition queries and local computational prices
"""
from operator39 import ACTIONS, require
STAY = len(ACTIONS)


def stream(book,plan,history=False):
    # Skip the controller altogether when there is no change in the table.
    start,*moves = plan
    contextual = len(moves)==11
    if contextual:
        second = moves.pop(0)
    enabled = any(v not in (start,STAY) for v in moves)
    action = start
    spend = controls = changes = 0
    log = []
    for i,(_,_,fees,sites) in enumerate(book):
        price = fees[action]
        spend += price
        if not enabled or i+1==len(book):
            continue
        controls += 1
        site = sites[action]
        choice = moves[site+5*int(contextual and action==second)]
        if choice not in (action,STAY):
            controls += 1
            changes += 1
            if history:
                log.append([i,site,action,choice,price])
            action = choice
    return dict(total=spend+controls,service=spend,control=controls,changes=changes,
                final=action,events=log)


def learn(records,base):
    cases = [r[:n] for r in records for n in (2,4,8,16)]
    seen = {}
    def grade(plan):
        if plan not in seen:
            scores = [stream(rows,plan) for rows in cases]
            seen[plan] = (sum(r["total"] for r in scores),sum(r["changes"] for r in scores),plan)
        return seen[plan]
    # Change a single transition or start instruction at a time.
    # Re-score downstream consequences, never swap in a hindsight trace.
    paths = []
    for seed in ((base,)*6,(base,)+(STAY,)*5):
        best = grade(seed)
        path = [best]
        while True:
            plan = best[-1]
            candidates = [grade(plan[:i]+(k,)+plan[i+1:]) for i in range(6)
                          for k in range(STAY+int(i>0))]
            nxt = min(candidates)
            if nxt[:2]>=best[:2]:
                break
            best = nxt
            path.append(nxt)
        paths.append(path)
    best = min(p[-1] for p in paths)
    print("stopping feedback",best,"visited",len(seen),flush=True)
    return best[-1],dict(paths=paths,tested=len(seen),space=STAY*(STAY+1)**5,
                         rows_scored=len(seen)*sum(map(len,cases)))


def learn_pair(records,pair):
    # The two best fixed routines on practice can condition the next
    # instruction on both the halt site and the currently active routine.
    # No dependence on the name, index or length of the test regime.
    cases = [r[:n] for r in records for n in (2,4,8,16)]
    seen = {}
    def grade(plan):
        if plan not in seen:
            scores = [stream(rows,plan) for rows in cases]
            seen[plan] = (sum(r["total"] for r in scores),sum(r["changes"] for r in scores),plan)
        return seen[plan]
    paths = []
    a,b = pair
    for start,other in ((a,b),(b,a)):
        for seed in ((start,)*10,(start,)*5+(other,)*5):
            best = grade((start,other)+seed)
            path = [best]
            while True:
                p = best[-1]
                nxt = min(grade(p[:i]+(a+b-p[i],)+p[i+1:]) for i in range(2,12))
                if nxt[:2]>=best[:2]:
                    break
                best = nxt
                path.append(nxt)
            paths.append(path)
    best = min(p[-1] for p in paths)
    print("contextual",best,"visited",len(seen),flush=True)
    return best[-1],dict(paths=paths,tested=len(seen),space=2048,
                         rows_scored=len(seen)*sum(map(len,cases)))


def encode(rule,initial,plan):
    if len(plan)==6:
        return [rule,initial,0]+list(plan)
    a,b,*tab = plan
    require(len(tab)==10 and set(tab)<={a,b}, "transition")
    mask = sum(int(x==b)<<i for i,x in enumerate(tab))
    return [rule,initial,1,a,b,mask%256,mask//256]


def decode(program):
    rule,initial,mode,*data = program
    if mode==1:
        a,b,lo,hi = data
        plan = (a,b)+tuple((a,b)[((lo+256*hi)>>i)&1] for i in range(10))
    else:
        plan = tuple(data)
    require(encode(rule,initial,plan)==program, "noncanonical")
    return rule,initial,plan
