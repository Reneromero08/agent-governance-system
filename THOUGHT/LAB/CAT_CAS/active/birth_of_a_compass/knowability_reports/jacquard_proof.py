"""Hindsight audit of two consecutive linear replacements on a frozen prefix.

FRAME: readout
OFF-FRAME: anonymous route learning from disposable rehearsals
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B jacquard_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, compile predictable experiments across unidentified recurring routes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference with simulated distributed reads
"""
from collections import Counter,defaultdict
from itertools import combinations
from pathlib import Path
import json

from audit_jacquard import digest,open_record,routes,KIND
from verify_jacquard import audit_round


def span(pairs,width,state):
    words = [state[i]^state[j] for i,j in pairs]
    columns = [0]
    for k in range(width):
        field = int.from_bytes(bytes((w>>k)&1 for w in words),'little')
        columns += [x^field for x in columns]
    return columns


def double(prefix,width,p,q):
    # The later output may use every old bit as well as the first new bit.
    buckets = defaultdict(list)
    for i,v in enumerate(prefix):
        buckets[v].append(i)
    pairs = [ij for group in buckets.values() for ij in combinations(group,2)]
    first = [prefix[i] for i in p]
    second = span(pairs,width,[prefix[i] for i in q])
    gain = 0
    for f,shifted in zip(span(pairs,width,first),span(pairs,width,[first[i] for i in q])):
        gain = max(gain,max((f|x).bit_count() for x in second),
                   max((f|(x^shifted)).bit_count() for x in second))
    return len(pairs)-gain


def check(bits,logs,path):
    h = [bits]
    events = []
    z = [0]*256
    for j,row in enumerate(logs):
        t,u = divmod(j,3)
        mask = set(row['mask'])
        reply = [int(h[-1][i] in mask) for i in path[t]]
        if u<2:
            z = [2*a+b for a,b in zip(z,reply)]
        else:
            new = [2*a+b for a,b in zip(h[-1],reply)]
            events.append(audit_round(h[-1],z,h[-2] if t else None,path[t],new,t))
            h.append(new)
    links = []
    for j in range(1,8):
        a,b = events[j-1:j+1]
        if a['strict'] and b['strict'] and b['novel']:
            best = double(h[j-1],j,path[j-1],path[j])
            links.append([j+1,b['pairs'],best])
    longest = []
    successful = {t-1 for t,actual,best in links if actual<best}
    for j,actual,best in links:
        # The same old address implies identical earlier messages, even
        # including the first round of this link and both of its pilots.
        i,l,a,b = events[j-1]['novel']
        assert h[j-2][a]==h[j-2][b] and h[j-1][a]!=h[j-1][b]
        assert all((h[t//3][a] in logs[t]['mask'])==(h[t//3][b] in logs[t]['mask'])
                   for t in range(3*(j-1)))
        assert any((h[j-1][a] in row['mask'])!=(h[j-1][b] in row['mask'])
                   for row in logs[3*(j-1):3*(j-1)+2])
        assert h[j][i]!=h[j][l]
    for end in sorted(successful):
        buckets = defaultdict(list)
        for i,v in enumerate(h[end]):
            buckets[v].append(i)
        for group in buckets.values():
            for i,l in combinations(group,2):
                if h[end+1][i]==h[end+1][l]:
                    continue
                chain = []
                for t in range(end,0,-1):
                    a,b = path[t][i],path[t][l]
                    if t not in successful or h[t-1][a]!=h[t-1][b]:
                        break
                    assert h[t][a]!=h[t][b]
                    pilots = [u for u in (0,1) if
                              (h[t][a] in logs[3*t+u]['mask'])!=(h[t][b] in logs[3*t+u]['mask'])]
                    assert pilots
                    chain.append([t+1,i,l,a,b,pilots])
                    i,l = a,b
                if len(chain)>len(longest):
                    longest = chain[::-1]
    return links,longest


def main(sources):
    assert __debug__
    packet = open_record(Path('jacquard.holo').read_bytes(),
                         'dc9efdaef46c6d32372075de08272a846f268aee425e7acfe66b10e1b8375a74',KIND)
    raw = Path('jacquard_ledger.json').read_bytes()
    assert digest(raw)=='5375b8fbfe3f4ef71b9e213ae106547bcf3fea103fafa75464452ec891b5ebe8'
    ledger = json.loads(raw)
    for k,cases in ledger.items():
        for mode in ('live','linear'):
            rows,chains = [],[]
            for i,c in enumerate(cases):
                log = packet[k][i]['logs'][mode]
                # Restore physical order from the archived source only in this audit.
                bits = sources[k][i][1]
                assert sources[k][i][0]==packet[k][i]['file']
                links,chain = check(bits,log,routes(i))
                chains.append(chain)
                if mode=='live':
                    assert [x[0] for x in links]==c['links']
                rows.append(links)
            signed = Counter((b>a)-(b<a) for links in rows for j,a,b in links)
            tiles = sum(any(a<b for j,a,b in links) for links in rows)
            print(k,mode,'tiles with links',sum(map(bool,rows)),'lose/tie/win',signed,
                  'strict tiles',tiles,'first file',rows[0],flush=True)
            i = max(range(len(chains)),key=lambda j:len(chains[j]))
            print('linked transitions',Counter(map(len,chains)),i,chains[i],rows[i],flush=True)
    return True


if __name__=='__main__':
    from audit_jacquard import ROOT,exclusions,extract
    prior = open_record((ROOT/'twill.holo').read_bytes(),
        '41b364e7eaffa5b4a7aca2c743b3f1a1194de0a9312fbfcf1006fc8e92e20ce9','compass.twill.v1')
    seen = exclusions()
    seen.update(r['file']['sha'] for k in ('twill-code','twill-images') for r in prior[k])
    sources = {'jacquard-source':extract(0,seen),'jacquard-optics':extract(2,seen)}
    main(sources)
