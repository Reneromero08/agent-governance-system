"""Independent shift lower bound and audit of experiment and control receipts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B echo_certificate.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, self-generated tests and representation growth from complex returns
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite linear software experiments with exact complex observations
"""
from collections import Counter,deque
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent


def move(n,i,letter,forward):
    if i is None or letter in '23':
        return i
    target = i+(1 if letter==forward else -1)
    return target if 0<=target<n else None


def separate(n,forward):
    # Reachable pairs of basis positions, including the extinguished vector.
    queue = deque([((0,0),'')])
    seen = set()
    while queue:
        (i,j),w = queue.popleft()
        if (i,j) in seen:
            continue
        if (i==0)!=(j==0):
            return w,len(seen)
        seen.add((i,j))
        for c in '0123':
            queue.append(((move(n,i,c,forward),move(n-1,j,c,forward)),w+c))
    raise AssertionError('no distinguishing word')


def audit():
    data = list(map(json.loads,(HERE/'echo_stream.jsonl').read_text().splitlines()))
    assert len(data)==36
    out = {}
    for name in data[0]['arms']:
        arms = [r['arms'][name] for r in data]
        counts = Counter(a['status'] for a in arms)
        out[name] = dict(counts=counts,
                         **{k:sum(a[k] for a in arms)
                            for k in ('reads','letters','ops','terms','comparisons','proposed')},
                         calibration={k:sum(a.get('calibration',{}).get(k,0) for a in arms)
                                      for k in ('reads','ops')})
        assert all(2*a['letters']==a['ops'] for a in arms)
    paths = {}
    archive = {}
    blocked = []
    strict = Counter()
    levels = Counter()
    labels = 0
    for i,r in enumerate(data):
        live = r['arms']['live']
        assert live['status']=='certified'
        assert live['rank']==len(live['prep'])==len(live['tests'])==r['dimension']
        assert live['calibration']['reads']==live['rank']
        assert live['start']==archive.get(r['device'],live['start'])
        assert set(live['start'])-set(live['after'])=={e[0] for e in live['eliminated']}
        archive[r['device']] = live['after']
        strict[live['strict']] += 1
        blocked.extend(live['ablations'].values())
        for k,e in enumerate(live['events'],1):
            assert e['k']==len(e['p'])==len(e['q'])
            assert e['p'][:-1]==live['prep'][e['parent']] and e['parent']<k
            assert e['p']==live['prep'][k] and e['q']==live['tests'][k]
            assert e['measured']!=e['predicted']
            levels[e['k']] += 1
        labels += live['digest']!=r['arms']['erased']['digest']
        if r['round']==10:
            n = r['dimension']
            forward = '0' if i%2==0 else '1'
            word,count = separate(n,forward)
            last = live['events'][-1]
            assert word==last['p']+last['q'] and len(word)==2*(n-1)
            assert live['strict']==n-1 and len(live['ablations'])==n-2
            assert last['predicted']=='0' and last['measured']=='1'
            paths[r['device']] = dict(shortest=word,visited=count,actions=len(word),
                                     direct_words=sum(4**k for k in range(len(word)+1)))
    return dict(arms=out,paths=paths,strict=dict(sorted(strict.items())),
                depths=dict(sorted(levels.items())),changed_transcripts=labels,
                deletion=dict(count=len(blocked),statuses=Counter(a['status'] for a in blocked),
                              totals={k:sum(a[k] for a in blocked) for k in ('reads','ops','terms')}))


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['record'],['check'])
    path = HERE/'echo_receipt.json'
    record = json.dumps(audit(),indent=2,sort_keys=True)+'\n'
    if sys.argv[1]=='record':
        with path.open('x') as f:
            f.write(record)
    assert path.read_text()==record
    print(record)
