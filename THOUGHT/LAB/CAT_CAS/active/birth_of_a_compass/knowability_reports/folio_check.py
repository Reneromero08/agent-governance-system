"""Independent exhaustive local interpreter and causal interventions.

FRAME: readout
OFF-FRAME: pure conditional cells with complete read traces
CARRIER: catalytic_tape
REPRO: python3 -B folio_check.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, turning local observations into executable experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
"""
import json
from pathlib import Path


def transcript(n, wiring, machine, x, flip=None):
    bits = [x>>i&1 for i in range(n)]
    events, response = set(), []
    for op,ports in wiring:
        tree = machine[op]
        key = op+'/'
        path = []
        while type(tree) is list:
            events.add(key)
            port = tree[0]
            path.append(port)
            v = bits[ports[port]]
            tree = tree[1+v]
            key += str(v)
        events.add(key)
        bits.append(tree ^ (flip == key))
        response.append([path,bits[-1]])
    return events,response


def readback(sheet, run, previous):
    facts = previous.copy()
    time = {k:-1 for k in facts}
    n,wiring = sheet['n'],sheet['wiring']
    for i,q in enumerate(run['trials']):
        assert 0 <= q['mask'] < 1<<n
        events,seen = transcript(n,wiring,sheet['machine'],q['mask'])
        assert seen == q['response'] and set(q['targets']) <= events - facts.keys()
        bits = [q['mask']>>j&1 for j in range(n)]
        for (op,ports),(path,out) in zip(wiring,seen,strict=True):
            key = op+'/'
            for p in path:
                time.setdefault(key,i)
                assert facts.setdefault(key,p) == p
                key += str(bits[ports[p]])
            time.setdefault(key,i)
            assert facts.setdefault(key,-1-out) == -1-out
            bits.append(out)
    return facts,time


def exhaustive(sheet, run, facts, time):
    # Independently date each reachable prefix. When did every ancestor
    # instruction necessary to establish its activation first become known?
    n = sheet['n']
    earliest = {}
    for j in range((n-2)//8):
        cells = sheet['wiring'][12*j:12*j+12]
        local = [0,1]+list(range(2+j*8,10+j*8))
        for x in range(1024):
            data = {a:((x>>i)&1,-1) for i,a in enumerate(local)}
            for h,(op,ports) in enumerate(cells):
                node = sheet['machine'][op]
                k,dep = op+'/',-1
                while True:
                    earliest[k] = min(dep,earliest.get(k,dep))
                    dep = max(dep,time[k])
                    if type(node) is int:
                        assert facts[k] == -1-node
                        data[n+12*j+h] = node,dep
                        break
                    assert facts[k] == node[0]
                    bit,t = data[ports[node[0]]]
                    dep = max(dep,t)
                    k += str(bit)
                    node = node[1+bit]
    for i,q in enumerate(run['trials']):
        assert {k for k,t in earliest.items() if t<i<=time[k]} == set(q['gaps'])
    assert all(t<len(run['trials']) for t in time.values())
    return len(earliest)


def causal(sheet,run,facts,time):
    trials = run['trials']
    paths, strict = {},{}
    links = []
    for i,q in enumerate(trials):
        if i == 0:
            continue
        prev = trials[i-1]
        for leaf,t in time.items():
            if t != i-1 or facts[leaf] >= 0:
                continue
            for a in prev['targets']:
                if not leaf.startswith(a):
                    continue
                events,_ = transcript(sheet['n'],sheet['wiring'],sheet['machine'],q['mask'],leaf)
                for b in q['targets']:
                    if b in events:
                        continue
                    # A single changed return cannot remove a target that
                    # has a proof independent of that return.
                    new = b not in prev['gaps']
                    links.append([i,a,leaf,b,new])
                    key = (i,b)
                    for store in ([paths,strict] if new else [paths]):
                        option = store.get((i-1,a),[a])+[b]
                        if len(option) > len(store.get(key,[])):
                            store[key] = option
    def best(d):
        return max(d.values(),key=len,default=[])
    return dict(links=links,longest=best(paths),fresh=best(strict))


def certify(sheet, run, prior):
    facts,time = readback(sheet,run,prior)
    assert facts == run['program']
    reachable = exhaustive(sheet,run,facts,time)
    return facts,reachable,time


def check():
    previous = {}
    for line in Path(__file__).with_name('folio_stream.jsonl').read_bytes().splitlines():
        e = json.loads(line)
        for arm in ('live','single','uniform','cold','neg'):
            r = e[arm]
            p = previous.get(arm,{}) if arm != 'cold' else {}
            facts,count,times = certify(e['sheet'],r,p)
            previous[arm] = facts
            assert count == e['reachable']
            if arm == 'live':
                assert causal(e['sheet'],r,facts,times) == e['causal']
        print(e['label'],e['index'],e['reachable'],len(e['causal']['links']),
              e['causal']['longest'],e['causal']['fresh'])


if __name__ == '__main__':
    assert __debug__
    check()
