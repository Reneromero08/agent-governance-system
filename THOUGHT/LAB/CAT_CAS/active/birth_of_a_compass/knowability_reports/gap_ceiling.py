"""Independent pair graph, observed discovery depths, and ledger arithmetic.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B gap_ceiling.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, filling missing proof cells by generating rivals and new detectors
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite permutation columns of unknown size
"""
from collections import Counter,defaultdict,deque
from itertools import combinations
import json
from audit_gap import HERE,fresh,stress


def distances(w,s):
    states = set(range(s))
    pending = list(states)
    while pending:
        x = pending.pop()
        for y in list(states):
            for z in w[x][y],w[y][x]:
                if z not in states:
                    states.add(z)
                    pending.append(z)
    edges = defaultdict(set)
    cost = {}
    for x,y in combinations(sorted(states),2):
        if x<s:
            cost[x,y] = 0
        for partner in states:
            for a,b in ((w[partner][x],w[partner][y]),(w[x][partner],w[y][partner])):
                if a!=b:
                    edges[min(a,b),max(a,b)].add((x,y))
    queue = deque(cost)
    while queue:
        target = queue.popleft()
        for source in edges[target]:
            if source not in cost:
                cost[source] = cost[target]+1
                queue.append(source)
    assert len(cost)==len(states)*(len(states)-1)//2
    assert max(cost.values())<=max(0,len(states)-s-1)
    return cost


def check(r,w,s):
    d = distances(w,s)
    assert len(d)==r['states']*(r['states']-1)//2
    for a in (['checks'] if s==3 else ['live','legacy']):
        if r[a].get('status')=='cap':
            continue
        for i,j,k,x,y,h in r[a]['certs']:
            assert d[min(x,y),max(x,y)]==k
        assert r[a]['depth']<=max(d.values())
    return max(d.values())


def main():
    data = list(map(json.loads,(HERE/'gap_stream.jsonl').read_text().splitlines()))
    groups = defaultdict(list)
    stats = Counter()
    for r,(p,w) in zip(data[:144],fresh(),strict=True):
        assert p==r['panel']
        groups[p].append(r)
        n = r['states']
        assert len(r['events'])==n*n-n+3
        stats[p,check(r,w,3),r['checks']['rounds']] += 1
        for arm in r['arms'].values():
            assert arm['bill']==arm['reads']+arm['operations']+512*arm['lamps']
    print('group, ceiling, separate rounds',stats)
    scores = json.loads((HERE/'gap_pairs.json').read_text())['rows']
    for p,rows in groups.items():
        totals = {a:sum(r['arms'][a]['bill'] for r in rows) for a in rows[0]['arms']}
        print(p,totals)
        live = totals.pop('live')
        assert scores[p]['candidate']['value']==live/48
        assert scores[p]['baseline']['value']==min(totals.values())/48
        assert scores[p]['signal']==max(0,totals['short']-live)/48
        assert scores[p]['noise']==sum(r['noise'] for r in rows)==0
    events = [e for r in data[:144] for e in r['events']]
    print('positive',len(events),'first hits',sum(e[2]==e[3] and e[4]==0 for e in events),
          'new names',sum(e[4] for e in events),'batch sizes',Counter(e[4] for e in events))
    print('roles',Counter(e[-1] for e in events))
    print('live totals', {k:sum(r['arms']['live'][k] for r in data[:144])
                          for k in ('reads','operations','bytes','lamps','scores')})
    for r,(p,w) in zip(data[144:],stress(),strict=True):
        assert r['panel']==p and r['size']==len(w)
        print(p,len(w),check(r,w,2),[(r[a]['depth'],r[a]['rounds'],r[a]['reads'],
                                     r[a]['operations']) for a in ('live','legacy')])


if __name__=='__main__':
    main()
