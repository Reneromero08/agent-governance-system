"""Replay intervention certificates by expanding surviving boundaries.

FRAME: readout
OFF-FRAME: exact access under deletion of previously discovered relations
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error mortise_check.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, test necessity of an observed relation after recompilation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous software measurement, no hardware claim
"""
import json
import sys
from collections import Counter
from time import monotonic

from audit_linotype import ROOT,blocks,seal,pack,open_record,KIND,MODES,digest
from linotype import build,join,edges
from linotype_links import SHA


def terms(rows):
    # Square-free coefficients. A surviving seam sees at most two toggles.
    d = Counter()
    for row in rows:
        s = [None,-1]+row+[-1,None]
        for a,b,c,e in zip(s,s[1:],s[2:],s[3:]):
            left,right = (a,b),(c,e)
            first = a not in (None,-1,b)
            last = e not in (None,-1,c)
            if b!=-1 and c!=-1 and b!=c:
                d[frozenset([(b,c)]),b,c] -= 1
            if first:
                z = frozenset([left])
                d[z,left,c] += 1
                d[z,b,c] -= 1
            if last:
                z = frozenset([right])
                d[z,b,right] += 1
                d[z,b,c] -= 1
            if first and last and a!=e and b!=c:
                zz = frozenset([left,right])
                d[zz,left,right] += 1
                d[zz,left,c] -= 1
                d[zz,b,right] -= 1
                d[zz,b,c] += 1
    return d


def check(raw,log,path,mode,stats):
    previous = None
    for entry in path:
        depth,k,i,j = entry['key']
        shifted = raw.copy()
        shifted[i] = raw[i][:k]+raw[j][k:]
        shifted[j] = raw[j][:k]+raw[i][k:]
        assert raw[i][k-2**depth+1:k]==raw[j][k-2**depth+1:k]
        a,b = raw,shifted
        words = {x:bytes([x]) for x in range(256)}
        for left in log['left'][:depth]:
            tab = edges(a)
            assert tab==edges(b)
            start = len(words)
            rules = build(tab,left,start)
            oldwords = words.copy()
            words.update({v:words[x]+words[y] for v,(x,y) in rules.items()})
            pre,other = a,b
            a,b = join(a,rules),join(b,rules)
        observed,alt = edges(a),edges(b)
        assert observed!=alt
        if previous:
            before,opposed = previous
            assert before==tab
            diff = terms([pre[i],pre[j]])
            diff.subtract(terms([other[i],other[j]]))
            active = {z for (z,x,y),n in diff.items() if n}
            assert active and any(z<=set(rules.values()) for z in active)
            tests = {'strict':entry['strict'],'generous':entry['generous']} if mode=='old' else {mode:entry['test']}
            for name,test in tests.items():
                ban = set(map(tuple,test['ban']))
                assert all(before[p]!=opposed[p] and before[p]>0 for p in ban)
                if name in ('strict','single'):
                    assert all(not opposed[p] for p in ban)
                if name in ('single','one_changed'):
                    assert len(ban)==1
                hit = all(z&ban for z in active)
                assert hit==(test['bypass'] is None)
                if hit:
                    stats['verified'] += 1
                else:
                    # Turn the selective bypass into an ordinary complete
                    # coloring, with only the deleted recipes suppressed.
                    subset = set(map(tuple,test['bypass']))
                    left = {x for x,y in subset}
                    cut = {k:v for k,v in build(tab,left,start).items() if v not in ban}
                    assert subset<=set(cut.values())
                    assert edges(join(pre,cut))!=edges(join(other,cut))
                    stats['ordinary'] += 1
                if 'rewrite' in entry and entry['rewrite']['route'] is not None:
                    blocked = {(oldwords[u],oldwords[v]) for u,v in ban}
                    v = {x:bytes([x]) for x in range(256)}
                    g,h = raw,shifted
                    for actions in entry['rewrite']['route']:
                        r = dict(enumerate(map(tuple,actions),len(v)))
                        assert not ({x for x,y in r.values()}&{y for x,y in r.values()})
                        assert all((v[x],v[y]) not in blocked for x,y in r.values())
                        assert edges(g)==edges(h)
                        v.update({u:v[x]+v[y] for u,(x,y) in r.items()})
                        g,h = join(g,r),join(h,r)
                    assert edges(g)!=edges(h)
                    stats['cold'] += 1
        previous = observed,alt


def main():
    assert __debug__ and sys.argv[1:]==['check']
    start = monotonic()
    packet = open_record((ROOT/'linotype.holo').read_bytes(),SHA,KIND)
    blob = (ROOT/'mortise.json').read_bytes()
    data = json.loads(blob)
    seen = set()
    for k,ext in [('splice-python',b'.py'),('splice-lean',b'.lean')]:
        stats = Counter()
        for (tag,raw),bank,row in zip(blocks(ext,seen),packet[k],data[k],strict=True):
            assert tag==bank['source']
            for which in ('early','path'):
                check(raw,bank['live'],row[which],'old',stats)
            for arm in MODES:
                for mode,path in row[arm]['witnesses'].items():
                    check(raw,bank[arm],path,mode,stats)
        print(k,stats,flush=True)
    print(digest(blob),'wall',monotonic()-start)


if __name__=='__main__':
    main()
