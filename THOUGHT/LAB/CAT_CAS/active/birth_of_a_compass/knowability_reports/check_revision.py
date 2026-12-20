"""Exhaustive semantic audit and unannounced changes, separate from the learner.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B check_revision.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, revise a predictive relation after acquiring new actions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact deterministic register model, no hardware or learning-speed claim
"""
from collections import Counter
from itertools import combinations, permutations
from random import Random
from joint import I, build, ring
from check_joint import controls, obstruction
from check_wall import machine, effect, transpose
from wall import relation, expand
from transfer_wall import lessons, command
from revise import Compass, Laws, QUESTIONS
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ALL = set(map(bytes,permutations(I)))


def apparatus(p,b):
    # Check each physical program once on both layers. Score future attempts
    # by exact comparison to those effects, without giving the learner a label.
    ops = machine(controls(p),p)
    word,_ = expand(b)
    kit = {}
    for i,j in combinations(I,2):
        outcome = effect(ops,command(word,i,j))
        assert outcome==transpose(i,j)
        kit[(1<<i)|(1<<j)] = bytes(outcome[:8])
    return kit


def oracle(book,b):
    group = lessons(b)
    assert len(group)==336
    # Independent right-factor census. Replacing p with p times an old
    # action must not trigger revision. No calls to infer() here.
    truth = []
    seen = set()
    for p in sorted(h for h in ALL if h[:3]==bytes((0,1,2))):
        table = {}
        for h in group:
            v = bytes(map(p.__getitem__,h))
            table[v[:3]] = v
            seen.add(v)
        assert len(table)==336
        truth.append(table)
    assert seen==ALL and len(book.tables)==len(truth)
    assert all(truth[i]==book.tables[book.frames.index(table[bytes((0,1,2))])]
               for i,table in enumerate(truth))
    return truth


def event(table,t,kit,agent):
    proposal = agent.ask(t)
    actual = table[t]
    # Does the achieved exchange move the first requested image to the other?
    ok = kit[proposal][actual[6]]==actual[7]
    before = agent.live
    reset = agent.observe(t,proposal,ok)
    return ok,reset,before.bit_count(),agent.live.bit_count()


def assess():
    totals = Counter()
    census = Counter()
    trace = []
    for idx,tail in enumerate(permutations(I[1:])):
        p = (0,)+tail
        b = ring(p)
        if build(b)[0] is not None or obstruction(controls(p))!=(4,336):
            continue
        kit = apparatus(p,b)
        moves = [kit[3<<i] for i in range(7)]
        f = {w[:3]:w[3] for w in relation(b)}
        book = Laws(f,moves)
        truth = oracle(book,b)
        totals['systems'] += 1
        assert len(book.frames)==120
        # Reachable cycles of the scope graph include cancellations.
        assert all(book.transitions[nxt][j]==i for i,row in enumerate(book.transitions)
                   for j,nxt in enumerate(row))
        signatures = [bytes((1<<r[t][6])|(1<<r[t][7]) for t in QUESTIONS) for r in truth]
        census['distinct signatures',len(set(signatures))]+=1
        for sig in signatures[1:]:
            totals['stale hits'] += sum(x==y for x,y in zip(sig,signatures[0]))
            totals['stale trials'] += len(sig)
        # Precomposition swaps 3,4 and is invisible for every unordered query.
        for r in truth[0].values():
            other = r[:3]+r[4:5]+r[3:4]+r[5:]
            assert other[:3]==r[:3] and other[6:]==r[6:] and other!=r
            totals['invisible twins'] += 1
        orders = []
        for phase in (0,1):
            order = list(QUESTIONS)
            Random(951000+idx*2+phase).shuffle(order)
            orders.append(order)
        for number,table in enumerate(truth):
            agent = Compass(book)
            # No feedback sees only identical ordered triples for every scope.
            # The old answer stays frozen in that control.
            for name,target,order in [('out',table,orders[0]),('back',truth[0],orders[1])]:
                tested = set()
                errors = 0
                alarm = None
                for tick,t in enumerate(order*2,1):
                    tested.add(t)
                    ok,reset,left,right = event(target,t,kit,agent)
                    if number and name=='out' and not trace and len(tested)==1:
                        sample = []
                    if number and name=='out' and not trace:
                        sample.append([list(t),ok,reset,left,right])
                    errors += int(not ok)
                    if reset and alarm is None:
                        alarm = tick
                    # Oracle checks only. A correct singleton cannot change
                    # during the rest of this stable segment (proved by oracle).
                    answer = agent.committed()
                    if answer is not None and book.tables[answer]==target:
                        break
                else:
                    totals[name+' unresolved']+=1
                    continue
                if number and name=='out' and not trace:
                    trace = [list(p),list(table[bytes((0,1,2))]),sample]
                if not number:
                    assert not errors and not alarm
                    totals['no-change checks']+=1
                    continue
                totals[name+' committed']+=1
                totals[name+' feedback']+=tick
                totals[name+' misses']+=errors
                census[name+' delay',tick]+=1
                census[name+' first alarm',alarm or 0]+=1
                remaining = set(QUESTIONS)-tested
                totals[name+' unseen triples']+=len(remaining)
                for fresh in remaining:
                    assert book.tables[answer][fresh][3:6]==target[fresh][3:6]
    assert totals['systems']==160
    return dict(counts=dict(totals),histograms={k:{str(i):v for (key,i),v in census.items() if key==k}
            for k in sorted({k for k,_ in census})},first_trace=trace)


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in (['record'],['check']):
        raise SystemExit('Require assertions and record or check')
    result = assess()
    raw = json.dumps(result,indent=2,sort_keys=True)+'\n'
    path = HERE/'revision_results.json'
    if sys.argv[1]=='record':
        with path.open('x') as f:
            f.write(raw)
    else:
        assert raw==path.read_text()
    print(result['counts'])
    for k,h in result['histograms'].items():
        print(k,min(map(int,h)),max(map(int,h)),sum(h.values()))
