"""Carry possible future observations as message classes and test them independently.

FRAME: bridge
CONSTRUCTION INPUTS: public sets of permitted calibration events and reopened message program
VERIFICATION INPUTS: direct replay of all commitments and feasible future observations
CARRIER: catalytic_tape
REPRO: python -B run_memory.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when to preserve an observation for a later decision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded public calibration histories with a one-way memory channel
"""
from collections import defaultdict
from itertools import combinations
from random import Random
from evidence import check,ident
from merge_language import permit,legacy
from messages import arrange


def direct(records):
    purchase,decision = {},{}
    for a,u,x,y,t,c,_ in records:
        if purchase.setdefault((c,a),u)!=u:
            return False
        if u and decision.setdefault((c,a,t,x),y)!=y:
            return False
    return True


def edges(events,allowed):
    adj = [set() for _ in events]
    for i,j in combinations(range(len(events)),2):
        if not allowed(events[i],events[j]):
            adj[i].add(j)
            adj[j].add(i)
    return adj


def pack(adj,reader):
    check(reader[11][3:5]==[3,0],'Changed inherited packing order')
    return arrange(list(range(len(adj))),adj,reader[11][3:])


def solve(adj,start):
    # Exact independent lower/control via exhaustive canonical colorings.
    count = 0
    n = len(adj)
    def visit(todo,sets,k):
        nonlocal count
        count += 1
        if not todo:
            return [sorted(s) for s in sets]
        i = max(todo,key=lambda v:(sum(bool(s&adj[v]) for s in sets),len(adj[v]),-v))
        for j in range(min(k,len(sets)+1)):
            if j==len(sets):
                out = visit(todo-{i},sets+[{i}],k)
            elif not adj[i]&sets[j]:
                copy = list(sets)
                copy[j] = sets[j]|{i}
                out = visit(todo-{i},copy,k)
            else:
                continue
            if out:
                return out
        return None
    for k in range(1,len(start)):
        candidate = visit(set(range(n)),[],k)
        if candidate:
            return candidate,count
    return start,count


def score(groups,events):
    # Decoder tables are formed only from the union of histories
    # assigned a message. Give the receiver no original history index.
    intents,labels = defaultdict(set),defaultdict(set)
    for i,g in enumerate(groups):
        for j in g:
            for a,u,x,y,t,c,_ in events[j]:
                intents[i,c,a].add(u)
                if u:
                    labels[i,c,a,t,x].add(y)
    def outcomes(kept):
        losses = [0,0,0]
        for i,g in enumerate(groups):
            for j in g:
                for a,u,x,y,t,c,_ in events[j]:
                    if i not in kept:
                        losses[0] += 1
                    elif intents[i,c,a]!={u}:
                        losses[1] += 1
                    elif u and labels[i,c,a,t,x]!={y}:
                        losses[2] += 1
        return losses
    n = len(groups)
    # Fixed four-bit channel. On overflow reserve one refusal message.
    chosen = sorted(range(n),key=lambda i:-sum(len(events[j]) for j in groups[i]))
    full = outcomes(range(n))
    capped = outcomes(set(chosen[:15] if n>16 else chosen))
    return dict(messages=n,bits=(n-1).bit_length(),route=len(intents),decode=len(labels),
                failed=full,cap16=capped,assignment=ident(groups))


def evaluate(events,reader,exact=False):
    check(all(direct(e) for e in events),'Invalid individual history')
    hand = edges(events,lambda a,b:direct(a+b))
    controls = {'raw':[[i] for i in range(len(events))],
                'route':pack(edges(events,legacy(reader[10],reader[11])),reader),
                'direct':pack(hand,reader)}
    for step in (17,18,19):
        model = edges(events,lambda a,b:permit(reader[step],a,b))
        if step==19:
            check(model==hand,'Deployment conflict')
        controls[str(step)] = pack(model,reader)
    check(controls['19']==controls['direct'],'Changed tie order')
    attempts = 0
    if exact:
        controls['best'],attempts = solve(hand,controls['direct'])
    result = {method:score(groups,events) for method,groups in controls.items()}
    check(not any(result['19']['failed']),'Bad receiver')
    return dict(size=len(events),entries=sum(map(len,events)),graph=ident(list(map(sorted,hand))),
                edges=sum(map(len,hand))//2,results=result,optimal_steps=attempts,
                learned=controls['19'],bank=ident(events))


def synthetic(n,trial):
    # Latent task-dependent codebooks. Local programs receive only the
    # calibration lists with outcome labels on possible observations.
    rng = Random(41831211+41*n+trial)
    actions = list(range(7))
    contexts = rng.sample(range(20,90),5)
    labels = rng.sample(range(1000,2000),6)
    tags = rng.sample(range(70,300),4)
    readings = rng.sample(range(120,700),5)
    templates = []
    for _ in range(8):
        use = {(c,a):rng.randrange(4)>0 for a in actions for c in contexts}
        templates.append((use,rng.randrange(1000000)))
    histories = []
    for j in range(n):
        use,key = rng.choice(templates)
        out = []
        for c,a in rng.sample(list(use),8):
            for t,x in rng.sample([(t,x) for t in tags for x in readings],2):
                y = labels[(key+(c+1)*a+t*x)%len(labels)]
                out.append((a,int(use[c,a]),x,y,t,c,rng.randint(0,99)))
        rng.shuffle(out)
        histories.append(out)
    rng.shuffle(histories)
    return histories
