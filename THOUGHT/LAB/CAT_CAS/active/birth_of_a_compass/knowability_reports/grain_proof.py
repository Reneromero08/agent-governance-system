"""Independent certificates for observer lifts, four-point obstructions and costs.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_grain.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discovering the unit of action and feeding the result back
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible switchboards, no hardware claim
"""
from collections import Counter, deque
from itertools import permutations, product
import json
from pathlib import Path

from audit_kindling import plant
from audit_switchyard import reach
from grain import refine
from motif_limits import execute


def induce(c, perm):
    edges = { (c[x],c[y]) for x,y in enumerate(perm) }
    assert len(edges) == len(set(c)) == len(dict(edges))
    return bytes(dict(edges)[x] for x in range(len(edges)))


def actions(cols):
    start = bytes(range(8))
    known = {start}
    todo = deque(known)
    ops = [bytes(t)+bytes(248) for t in cols]
    while todo:
        s = todo.popleft()
        for a in ops:
            v = s.translate(a)
            if v not in known:
                known.add(v)
                todo.append(v)
    return known


def disjoint(t):
    if any(sum(x != y for x,y in enumerate(c)) != 6 for c in t):
        return False
    return len({x for c in t for x,y in enumerate(c) if x == y}) == 6


def census():
    odd = [i for i in range(16) if i.bit_count() % 2]
    totals = Counter()
    shifts = {bytes(x ^ d for x in range(8)) for d in range(1,8)}
    for g in product(odd,repeat=3):
        t = plant([1,2,4],[(i,[j for j in range(3) if i != j],g[i]) for i in range(3)])
        if len(reach(t)[0]) != 8:
            assert not disjoint(t)
            totals['disconnected'] += 1
            continue
        group = actions(t)
        if disjoint(t):
            assert len(group) == len({s[:3] for s in group}) == 336
            assert not group & shifts
        else:
            assert len(group) == 40320 and shifts <= group
        totals[len(group)] += 1
    print('all essential quadratic triples',totals)
    assert totals == {'disconnected':360,336:8,40320:144}


def colors(cols):
    # Enumerate orbits of simultaneous experiments, without enumerating words.
    def orbits(k):
        label = {}
        for start in permutations(range(8),k):
            if start in label:
                continue
            label[start] = start
            queue = deque([start])
            while queue:
                s = queue.popleft()
                for a in cols:
                    v = tuple(a[x] for x in s)
                    if v not in label:
                        label[v] = start
                        queue.append(v)
                    assert label[v] == start
        return label
    assert len(set(orbits(3).values())) == 1
    label = orbits(4)
    assert sorted(Counter(label.values()).values()) == [336]*5
    return label


def walls(rows):
    for i in (2,7):
        r = rows[i]
        t = plant(r['basis'],r['gates'])
        view, = [v for v in r['live']['views'] if not v['issued']]
        c = view['classes']
        z = [induce(c,a) for a in t]
        assert max(c) == 7 and disjoint([a for a in z if a != bytes(range(8))])
        label = colors(z)
        assert all(label[s] == label[tuple(a[x] for x in s)] for s in label for a in z)
        if i == 2:
            assert [j for j in range(8) if label.get((6,7,4,j)) == label[0,1,2,3]] == [3]
        for p in view['targets']:
            goal = induce(c,[x ^ r['dirs'][p] for x in range(len(c))])
            s = next(s for s in label if label[s] != label[tuple(goal[x] for x in s)])
            dest = tuple(goal[x] for x in s)
            print('wall',i,p,s,dest,label[s],label[dest])


def no_alias(c, moves):
    unseen = set(range(len(c)))
    while unseen:
        start = min(unseen)
        todo = deque([start])
        unseen.remove(start)
        used = set()
        while todo:
            x = todo.popleft()
            if c[x] in used:
                return False
            used.add(c[x])
            for a in moves:
                if a[x] in unseen:
                    unseen.remove(a[x])
                    todo.append(a[x])
    return True


def lifts(rows):
    for r in rows:
        t = plant(r['basis'],r['gates'])
        assert r['live']['learned'] == r['direct']['learned']
        assert r['live']['later'] == r['direct']['later']
        assert [v['classes'] for v in r['direct']['views']] == [
            v['classes'] for v in r['live']['views']]
        for view in r['live']['views']:
            c = view['classes']
            projected = [induce(c,a) for a in t]
            keep = [i for i,a in enumerate(projected) if a != bytes(range(len(a)))]
            assert view['keep'] == keep and not view['leaks']
            for p in view['targets']:
                goal = [x ^ r['dirs'][p] for x in range(len(c))]
                induce(c,goal)
                assert no_alias(c,[t[i] for i in keep]+[goal])
        for p,w,test in r['fixed']+r['live']['learned']+r['live']['later']:
            assert execute(t,w) == [x ^ r['dirs'][p] for x in range(len(t[0]))]
            assert test['moves'] == 2*len(w)


def leak():
    t = plant([1 << i for i in range(6)],
              [(i,g,None) for i,g in enumerate(([0,6],[0,5],[1,2,3],[0,3],[0,3],[8,16,3]))])
    assert len(reach(t)[0]) == 64
    goal = [x ^ 32 for x in range(64)]
    c,trace = refine(bytes(x >> 5 for x in range(64)),t+[goal],Counter())
    assert max(c) == 31 and all(c[x] == c[x ^ 24] for x in range(64))
    projected = [induce(c,a) for a in t]
    assert bytes(range(32)) not in projected and projected[3] == projected[4]
    assert not no_alias(c,t+[goal])
    assert no_alias(c,[a for j,a in enumerate(t) if j != 4]+[goal])
    # A double finite difference of 1 + x0*x1 is constant.
    u = (0,1,2,0,2,1,0,2,1,0,1,2,1,2)
    v = (0,2,0,2,1,0,2,1,0,2,1,2,0,1)
    for w,d in ((u,1),(v,2)):
        assert execute(t,w) == [x ^ d for x in range(64)]
    w = (5,3,5,3)
    for a in (u,v):
        w += a+w+a[::-1]
    assert execute(t,w) == goal
    bad = execute(t,w+(3,4))
    assert induce(c,bad) == induce(c,goal)
    assert sum(x != y for x,y in zip(bad,goal)) == 48
    print('hidden damage',trace,len(w),len(w)+2,48)


def report(rows):
    print('boards, rejected draws, calibration, fixed, baseline wins',
          len(rows),sum(r['rejected'] for r in rows),sum(r['calibration']['reads'] for r in rows),
          sum(len(r['fixed']) for r in rows),sum(len(r['fixed']) == r['n'] for r in rows))
    print('fixed symbols',sum(len(w) for r in rows for p,w,test in r['fixed']))
    for key in ('live','flat','direct','three','cold'):
        results = Counter()
        misses = []
        stats = Counter()
        problems = Counter()
        for r in rows:
            a = r[key]
            programs = a['learned']+a['later']
            if len(programs)+len(r['fixed']) < r['n']:
                misses.append(r['i'])
            results['issued'] += len(programs)
            results['later'] += len(a['later'])
            results['length'] += sum(len(w) for p,w,t in programs)
            results['tests'] += sum(len(w)*(1 << r['n']) for p,w,t in programs)
            results['max_reads'] = max(results['max_reads'],r['calibration']['reads']+
                                       sum(len(w) for p,w,t in r['fixed']+programs))
            stats.update(a['cost'])
            for view in a['views']:
                stats.update(view['mining'])
                stats.update(view['search'])
                problems.update(x[2] for x in view['attempts'])
                results['views'] += 1
                results['small'] += int(max(view['classes'])+1 < 1 << r['n'])
                results['targets'] += len(view['targets'])
        print(key,dict(results),'miss',misses,dict(problems),dict(stats))


if __name__ == '__main__':
    assert __debug__
    data = list(map(json.loads,Path(__file__).with_name('grain_stream.jsonl').read_text().splitlines()))
    assert len(data) == 33
    report(data[:24])
    report(data[24:])
    lifts(data)
    walls(data)
    leak()
    census()
