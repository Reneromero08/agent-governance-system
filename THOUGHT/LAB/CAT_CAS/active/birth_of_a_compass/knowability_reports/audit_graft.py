"""Single-stream test with separate physical and inference interventions.

FRAME: readout
OFF-FRAME: bounded discovery in finite anonymous production networks
CARRIER: catalytic_tape
REPRO: python3 -B audit_graft.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, separating learned applicability from physical access
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software models, no hardware claim
"""
from collections import Counter
from itertools import combinations
from random import Random
from time import process_time
import json
import sys

from audit_vantage import ROOT,pack,digest,envelope,open_record,transition
from graft import Researcher

PLAN = ROOT.parents[3]/'_research/gates/compass-counterfactual/012.plan.json'
KIND = 'compass.graft.v1'
MODES = ['live','direct','cold','near','order','neg']
GROUPS = [(994101,48,(1,4,7)),(994201,72,(1,4,6)),(994301,96,(1,3,6))]


def world(seed,n,axes):
    rng = Random(seed)
    stock = set(rng.sample(range(n),n//4))
    pairs = rng.sample(list(combinations(range(n),2)),4*n)
    recipes = []
    for a,b in pairs:
        x = rng.getrandbits(9)
        t = rng.choice([i for i in range(n) if i not in stock and i not in (a,b)])
        recipes.append((a,b,x,t))
    while True:
        ok = set(rng.sample(range(8),4))
        if all(any((k^s) not in ok for k in ok) for s in (1,2,4)):
            break
    def enabled(x):
        return sum(((x>>a)&1)<<j for j,a in enumerate(axes)) in ok
    return stock,[(a,b,x,t if enabled(x) else -1) for a,b,x,t in recipes]


def play(board,budget,mode,history,erase=-1):
    stock,cards = board
    owned = stock.copy()
    pupil = Researcher('live' if mode=='neg' else mode,history)
    used = set()
    trace = []
    models = []
    inspections = 0
    loan = bytearray([201,37])
    pin = digest(loan)
    for step in range(budget):
        menu = {j:x^(511 if mode=='neg' else 0)
                for j,(a,b,x,_) in enumerate(cards)
                if j not in used and a in owned and b in owned}
        if not menu:
            break
        inspections += len(menu)
        j = pupil.choose(menu)
        assert j in menu
        used.add(j)
        old = loan[0]
        loan[0] ^= cards[j][3]+1
        t = (old ^ loan[0])-1
        loan[0] ^= cards[j][3]+1
        assert digest(loan) == pin
        fresh = t >= 0 and t not in owned
        if t >= 0:
            owned.add(t)
        before = pupil.family
        if step != erase:
            pupil.record(menu[j],int(t>=0))
        change = before != pupil.family
        trace.append([j,t,int(fresh),int(change)])
        if mode in ('live','cold','neg') and erase < 0:
            models.append(pupil.family)
    memory = pupil.export()
    return dict(trace=trace,found=len(owned-stock),inspections=inspections,
                models=models,bytes=len(pack([pupil.rows,memory,sorted(owned),trace]))),memory


def closure(board,drop=-1):
    stock,cards = board
    reached = set(stock)
    while True:
        more = {t for j,(a,b,_,t) in enumerate(cards)
                if j!=drop and t>=0 and a in reached and b in reached}
        if more <= reached:
            return reached
        reached.update(more)


def erosion(board,budget,live,history):
    cuts = []
    trace = live['trace']
    for i,(j,t,new,rev) in enumerate(trace):
        if not new:
            continue
        other,_ = play(board,budget,'live',history,i)
        steps = other['trace']
        assert steps[:i] == trace[:i] and steps[i][:3] == trace[i][:3]
        missing = {z for _,z,added,_ in trace if added}-{z for _,z,added,_ in steps if added}
        changed = i+1 < len(trace) and steps[i+1][0] != trace[i+1][0]
        reach = closure(board,j)
        cuts.append(dict(i=i,changed=changed,delta=live['found']-other['found'],
                         missing=sorted(missing),reachable=sorted(reach),actions=[s[0] for s in steps],
                         inspections=other['inspections']))
    return cuts


def paired(events):
    def score(mode):
        rounds = [e[mode] for e in events]
        return dict(value=sum(a['found'] for a in rounds),
                    costs=dict(inspections=max(a['inspections'] for a in rounds),
                               attempts=max(len(a['trace']) for a in rounds)))
    live = score('live')
    best = max((score(m) for m in MODES[1:-1]),key=lambda x:x['value'])
    return dict(candidate=live,baseline=best,signal=max(0,live['value']-score('cold')['value']),
                noise=sum(e['neg']['trace']!=e['live']['trace'] for e in events),
                valid=all(len(e[m]['trace'])<=e['n']//2 and e[m]['inspections']<=18432
                          for e in events for m in MODES),uncertainty=0)


def seal(name,data,record):
    path = ROOT/name
    if record:
        with path.open('xb') as f:
            f.write(data)
    assert path.read_bytes()==data
    print(name,len(data),digest(data),flush=True)


def main(mode):
    assert __debug__ and mode in ('record','check')
    plan = PLAN.read_bytes()
    memory = {m:[] for m in MODES}
    events = []
    packets = []
    history = []
    ledger = {}
    cpu = Counter()
    for label,(first,n,axes) in zip(json.loads(plan)['holdouts'],GROUPS,strict=True):
        group = []
        for seed in range(first,first+8):
            board = world(seed,n,axes)
            event = dict(seed=seed,n=n,possible=len(closure(board)-board[0]))
            prior = memory['live']
            for m in MODES:
                start = process_time()
                score,after = play(board,n//2,m,memory[m])
                if m=='live':
                    history.append(transition(prior,after,'project',len(packets)))
                    packet = envelope(KIND,after,history,
                                      'rank pairs of owned ingredients')
                    packets.append(packet)
                    after = open_record(packet,digest(packet),KIND)
                    event['pin'] = digest(packet)
                memory[m] = after
                event[m] = score
                cpu[m] += process_time()-start
            start = process_time()
            event['cuts'] = erosion(board,n//2,event['live'],prior)
            cpu['cuts'] += process_time()-start
            group.append(event)
        print(label,[sum(e[m]['found'] for e in group) for m in MODES],flush=True)
        ledger[label] = paired(group)
        events.extend(group)
    record = mode=='record'
    seal('graft.holo',packets[-1],record)
    seal('graft_stream.jsonl',b''.join(pack(e)+b'\n' for e in events),record)
    seal('graft_pairs.json',pack(dict(plan_sha256=digest(plan),trials=['stream'],
                                      rows=ledger))+b'\n',record)
    print('packet bytes',sum(map(len,packets)),max(map(len,packets)),dict(cpu))


if __name__=='__main__':
    main(sys.argv[1])
