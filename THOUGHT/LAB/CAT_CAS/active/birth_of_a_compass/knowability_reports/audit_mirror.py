"""Score committed forecasts on a continuous stream and test causal ancestry.

FRAME: readout
OFF-FRAME: reconstruction diagnostic on anonymous string services
CARRIER: catalytic_tape
REPRO: python3 -B audit_mirror.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, forecasting distinctions under inferred correspondences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim
"""
from collections import Counter
from fnmatch import fnmatchcase
from itertools import combinations,permutations
import json
from pathlib import Path
from random import Random
import sys
from time import process_time

from mirror import ABC, LIMIT, learn, partition
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'self_expanding_compass'))
from geometry import open_record, transition, envelope, pack, digest

KIND = 'compass.mirror.v1'
PIN = '5a30062b7cf7035746cca4b6d36ecade5a8de476a8327f036d32a54e1a3e9dfe'
ARMS = ('live','reverse','cold','roots','random','tour')
DIRTY = bytes(range(97,97+LIMIT))


def response(f,pair,w):
    x,y = pair
    if f==0:
        return w.find(x+y)
    if f==1:
        return w.count(x+y)
    if f==2:
        return int(fnmatchcase(w,'*'+x+'?'+y+'*'))
    if f==3:
        return w.partition(x)[2].count(y)
    return 0 if 'a' in w and len(w)>1 else w.find(x+y)


def trial(f,refs,incoming,mode,ban=None):
    commits = []
    tape = bytearray(DIRTY)
    size = Counter()

    def ask(rec):
        commits.append(digest(pack(rec)))
        w = rec['word']
        size['calls'] += len(refs)
        size['inputs'] += len(w)*len(refs)
        col = []
        for ref in refs:
            tape[:len(w)] = w.encode()
            try:
                value = response(f,ref,tape[:len(w)].decode())
                col.append(value)
                size['outputs'] += len(pack(value))
            finally:
                tape[:len(w)] = DIRTY[:len(w)]
            assert tape==DIRTY and digest(tape)==digest(DIRTY)
        return tuple(col)
    state,log,work = learn(ask,len(refs),incoming,640700+f,mode,ban)
    remaining = set(combinations(range(len(refs)),2))
    paths = []
    counts = Counter()
    for j,r in enumerate(log):
        core = {k:r[k] for k in ('word','parent','op','pred')}
        assert commits[j]==digest(pack(core))
        col = r['reply']
        new = {(x,y) for x,y in remaining if col[x]!=col[y]}
        assert r['gain']==len(new)
        remaining -= new
        path = [j] if new else []
        if r['pred'] is not None:
            parent = r['parent']
            law = dict(zip(ABC,r['op']))
            assert len(set(law.values()))==len(ABC) and parent<j
            source = log[parent]
            assert ''.join(law[x] for x in source['word'])==r['word']
            assert partition(source['reply'])!=ban
            pr = r['pred']
            assert sorted(i for g,_ in pr['hist'] for i in g)==list(range(len(refs)))
            ok = all(sorted(Counter(col[i] for i in g).items())==hist for g,hist in pr['hist'])
            assert ok==r['matched']
            inside = pr['low']<=len(new)<=pr['high']
            counts['forecasts'] += 1
            counts['wrong hist'] += int(not ok)
            counts['outside'] += int(not inside)
            counts['positive'] += int(bool(new) and ok)
            counts['lower'] += int(pr['low']>0)
            counts['false lower'] += int(pr['low']>len(new))
            if f<4:
                # Independent mapping on the actual service labels.
                for i,(x,y) in enumerate(refs):
                    assert col[refs.index((law[x],law[y]))]==source['reply'][i]
                assert ok and inside
            if new and ok and inside and pr['low']>0:
                path = paths[parent]+[j]
        paths.append(path)
        r['new'] = sorted(new)
    cost = size['calls']*16+size['inputs']
    stats = dict(service=dict(size),bill=cost,columns=len(log),work=work,
                 counts=dict(counts),missing=sorted(remaining),path=max(paths,key=len),
                 retained=len(pack(state)))
    return state,dict(log=log,stats=stats,commits=commits)


def remove(f,refs,incoming,live):
    s = live['stats']
    path = s['path']
    cuts = []
    depth = best = 0
    for x,y in zip(path,path[1:]):
        mask = partition(live['log'][x]['reply'])
        _,other = trial(f,refs,incoming,'live',mask)
        alt = other['stats']
        lost = sorted(set(live['log'][y]['new']) & set(alt['missing']))
        critical = bool(lost and not s['missing'] and alt['missing'])
        depth = depth+1 if critical else 0
        best = max(best,depth)
        cuts.append(dict(parent=x,child=y,lost=lost,critical=critical,
                         result=alt,pin=digest(pack(other))))
    return dict(depth=best,cuts=cuts)


def retain(file,data,record):
    path = ROOT/file
    if record:
        with path.open('xb') as output:
            output.write(data)
    assert data==path.read_bytes()


def run(record):
    original = open_record((ROOT/'spindle2.holo').read_bytes(),PIN,'compass.spindle.v1')
    seeds = [''.join(c for c in w if c in ABC)[:LIMIT] for w in original['bank']]
    initial = dict(maps=[],words=[s for s in seeds if s])
    states = {mode:{} if mode in ('cold','tour','random') else initial for mode in ARMS}
    history,rows = [],[]
    for f in range(5):
        refs = list(permutations(ABC,2))
        Random(962601+f).shuffle(refs)
        incoming = states['live']
        arms = {}
        for mode in ARMS:
            order = refs[::-1] if mode=='reverse' else refs
            t = process_time()
            before = states[mode] if mode!='cold' else {}
            state,data = trial(f,order,before,mode)
            if mode=='live':
                history.append(transition(before,state,'retain checked proposals',f))
                packet = envelope(KIND,state,history,'carry test proposals only')
                state = open_record(packet,digest(packet),KIND)
                if f==4:
                    retain('mirror.holo',packet,record)
            arms[mode] = data
            states[mode] = state
            s = data['stats']
            print(f,mode,s['columns'],s['bill'],len(s['missing']),s['counts'],s['path'],
                  round(process_time()-t,3),flush=True)
        assert [(r['word'],r['op'],r['reply']) for r in arms['live']['log']]==[
            (r['word'],r['op'],r['reply'][::-1]) for r in arms['reverse']['log']]
        test = remove(f,refs,incoming,arms['live'])
        print('depth',test['depth'],flush=True)
        rows.append(dict(family=f,refs=refs,incoming=incoming,arms=arms,
                         outgoing=states['live'],**test))
    data = b''.join(pack(r)+b'\n' for r in rows)
    retain('mirror_stream.jsonl',data,record)
    print(digest(data),len(data))


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['record'],['check'])
    run(sys.argv[1]=='record')
