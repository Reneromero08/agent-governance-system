"""Post-score proof witnesses for knowledge of physical necessity.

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
import json
from graft_limits import GROUPS, ROOT, accessible, links, world


def bridge(stock,cards,paid,drop,target):
    # A lower bound for every possible completion after deleting the parent.
    known = [(a,b,x,v if p in paid else -1) for p,(a,b,x,v) in enumerate(cards)]
    certain = accessible(stock,known,drop)
    if target in certain:
        return 'bypass',None
    exits = [p for p,(a,b,x,v) in enumerate(cards)
             if p not in paid and a in certain and b in certain and v>=0]
    if not exits:
        return 'necessary',None
    # Force all unpaid successful frontier edges to land back inside.
    closed = list(cards)
    for p in exits:
        a,b,x,_ = closed[p]
        allowed = certain-stock-{a,b}
        assert allowed, 'insufficient legal interior targets'
        closed[p] = (a,b,x,min(allowed))
    opened = closed.copy()
    h = exits[0]
    a,b,x,_ = opened[h]
    opened[h] = (a,b,x,target)
    for alt in (closed,opened):
        for p,(s,t,y,v) in enumerate(alt):
            assert (s,t,y)==cards[p][:3] and (v>=0)==(cards[p][-1]>=0)
            assert v<0 or (v not in stock and v not in (s,t))
            assert p not in paid or cards[p]==alt[p]
        assert target in accessible(stock,alt)
    assert accessible(stock,closed,drop)==certain
    assert target in accessible(stock,opened,drop)
    return 'ambiguous',(h,closed[h][-1],target)


def detour(stock,cards,trace,i,k,cap):
    # Find an explicit alternative from just BEFORE the omitted action.
    drop = trace[i][0]
    target = trace[k][1]
    initial = stock | {v for _,v,_,_ in trace[:i] if v>=0}
    seen = initial.copy()
    path = []
    while target not in seen:
        options = [j for j,(a,b,x,v) in enumerate(cards)
                   if j!=drop and a in seen and b in seen and v>=0 and v not in seen]
        assert options
        for j in options:
            v = cards[j][-1]
            if v not in seen:
                seen.add(v)
                path.append(j)
    need = {target}
    for j in reversed(path):
        a,b,_,v = cards[j]
        if v in need:
            need.update([a,b])
    path = [j for j in path if cards[j][-1] in need]
    reached = initial.copy()
    for j in path:
        a,b,_,v = cards[j]
        assert j!=drop and a in reached and b in reached
        reached.add(v)
    assert target in reached and len(path)<=cap-i
    return path


def bill(stock,cards,paid,drop,target):
    # Given all applicability bits, but no more outputs, each enabled
    # recipe inside the deleted-parent closure can itself hide the target.
    actual = accessible(stock,cards,drop)
    assert target not in actual
    need = {p for p,(a,b,x,v) in enumerate(cards)
            if p!=drop and p not in paid and v>=0 and a in actual and b in actual}
    for p in need:
        a,b,x,_ = cards[p]
        alternative = cards.copy()
        alternative[p] = (a,b,x,target)
        assert target not in (a,b) and target not in stock
        assert target in accessible(stock,alternative,drop)
    # Buy these cards in a reachable order using paid steps for free.
    pool = set(stock)
    left = need.copy()
    while True:
        old = len(pool)
        for p,(a,b,x,v) in enumerate(cards):
            if p!=drop and p in (paid | need) and v>=0 and a in pool and b in pool:
                pool.add(v)
                left.discard(p)
        if len(pool)==old:
            break
    assert not left and pool==actual
    return need


def joint(e,stock,cards):
    # Post-score counterexample. Use exactly the same policy, physical
    # outcomes and offers on the live path and its two pertinent omissions.
    from audit_graft import play, erosion
    prior = [row['live']['models'][-1] for row in
             map(json.loads,(ROOT/'graft_stream.jsonl').read_text().splitlines())
             if row['seed'] in (994208,994301)]
    assert len(prior)==2 and e['seed']==994302
    edits = {42,43,99}
    assert 3 not in stock
    for j in edits:
        a,b,x,t = cards[j]
        assert t>=0 and 3 not in (a,b,t)
    twin = [(a,b,x,3 if j in edits else t) for j,(a,b,x,t) in enumerate(cards)]
    inspected = set()
    for omit in (-1,7,8):
        left = play((stock,cards),48,'live',prior,omit)
        right = play((stock,twin),48,'live',prior,omit)
        assert left==right
        if omit<0:
            assert left[0]==e['live']
        else:
            cut, = [c for c in e['cuts'] if c['i']==omit]
            assert [r[0] for r in left[0]['trace']]==cut['actions']
        inspected.update(s[0] for s in left[0]['trace'])
    assert not edits & inspected
    other = dict(e,cuts=erosion((stock,twin),48,e['live'],prior))
    _,original = links(e,stock,cards)
    _,altered = links(other,stock,twin)
    assert not original['strict'] and {(7,8),(8,10)} <= set(altered['strict'])
    print('constructed twin',len(inspected),'paid recipes',altered['strict'])
    first = bill(stock,twin,inspected,288,64)
    second = bill(stock,twin,inspected,26,70)
    print('extra readings for twin',len(first),len(second),'union',len(first|second))


def main():
    assert __debug__
    counts = Counter()
    costs = []
    for line in (ROOT/'graft_stream.jsonl').read_text().splitlines():
        e = json.loads(line)
        _,n,axes = GROUPS[(e['seed']-994101)//100]
        stock,cards = world(e['seed'],n,axes)
        if e['seed']==994302:
            joint(e,stock,cards)
        _,edges = links(e,stock,cards)
        trace = e['live']['trace']
        paid = {r[0] for r in trace}
        for i,k in edges['used']:
            drop,target = trace[i][0],trace[k][1]
            kind,witness = bridge(stock,cards,paid,drop,target)
            if (i,k) in edges['physical']:
                cost = len(bill(stock,cards,paid,drop,target))
                costs.append(cost)
                assert (cost==0)==(kind=='necessary')
            assert kind=='ambiguous' or (kind=='necessary')==((i,k) in edges['physical'])
            for label,pairs in edges.items():
                if (i,k) in pairs:
                    counts[label,kind] += 1
            if (i,k) in edges['policy']:
                path = detour(stock,cards,trace,i,k,n//2)
                print(e['seed'],i,k,kind,witness,'detour',path,'budget',n//2-i)
    print(counts)
    print('separate bills',len(costs),min(costs),max(costs),sum(costs),sorted(costs))


if __name__=='__main__':
    main()
