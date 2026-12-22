"""Kauri protocol, custody, controls and gate ledger.

FRAME: readout
OFF-FRAME: active cross-encoder retrieval from reference similarities, 16 binary answers
CARRIER: catalytic_tape
REPRO: bash kauri.sh check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, compose experiments from communication failures across independent encoders
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite candidates, no deployment or unconstrained communication claim
"""
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from time import process_time,monotonic
import base64
import hashlib
import json
import re
import resource
import runpy
import sys
import zlib

import numpy as np
import kauri as K
from kauri import Frame,D,N,ask,train,selected,run,outcome
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'self_expanding_compass'))
from geometry import envelope,transition,open_record,pack,digest,LAB

POLICY = 'compass.kauri.v1'
PLAN = LAB/'_research/gates/compass-counterfactual/083.plan.json'
DOC = ROOT/'KAURI_TEST.md'
CONFIG = json.loads(PLAN.read_bytes())
assert digest(PLAN.read_bytes())=='37ea711ebfa31fe9b97c97baaebffb580d29c13c0cb6cf4fb0bd4964130614da'
assert digest(DOC.read_bytes())=='05ff2fdd87e86d4f6e4516862ab69a596eabf28e067460f17e932ae23c6cc67f'
MODEL = {m:(x,y) for m,x,y in re.findall(r'\| ([ABCD]) \| (\S+) \| ([0-9a-f]{40}) \|',DOC.read_text())}
assert len(MODEL)==4
DIR = Path.home()/'.cache/huggingface/hub'
METHODS = ['rawactive','rawfixed','axis','contrast','pole','random','top','variance','noise','fisher']
SEARCH = ['live','single','flat','delete','shuffle']
START = process_time(),monotonic()


def retain(name,data,write):
    blob = data if isinstance(data,bytes) else pack(data)+b'\n'
    path = ROOT/name
    if write:
        with path.open('xb') as handle:
            handle.write(blob)
    assert path.read_bytes()==blob,name
    return digest(blob)


def meter():
    return dict(cpu=process_time()-START[0],wall=monotonic()-START[1],
                rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def vocabulary():
    path = LAB/'EIGEN_HOLO/eigen_buddy/vector_communication/lib/large_anchor_generator.py'
    assert digest(path.read_bytes())=='dbc30148a5c89749cc742806c595307b9e1786c840fdfb9843fca19d13bcf069'
    words = runpy.run_path(str(path))['ANCHOR_777']
    assert len(words)==len({s.casefold() for s in words})==777
    return [words[i] for i in np.random.default_rng(92080).permutation(777)]


def encode(alias,words):
    import torch
    from sentence_transformers import SentenceTransformer
    torch.manual_seed(92080)
    torch.use_deterministic_algorithms(True)
    model,rev = MODEL[alias]
    snapshot = DIR/('models--sentence-transformers--'+model)/'snapshots'/rev
    path = snapshot/'model.safetensors'
    with path.open('rb') as file:
        pin = hashlib.file_digest(file,'sha256').hexdigest()
    assert pin==path.resolve().name
    net = SentenceTransformer(str(snapshot),device='cpu',local_files_only=True,trust_remote_code=False)
    net.eval()
    a = net.encode(words,batch_size=32,normalize_embeddings=True,show_progress_bar=False,
                   convert_to_numpy=True)
    assert a.dtype==np.float32 and np.isfinite(a).all() and len(a)==len(words)
    assert np.max(abs(np.linalg.norm(a,axis=1)-1))<1e-5
    return dict(alias=alias,snapshot=rev,weight=pin,shape=list(a.shape),
                pin=digest(a.tobytes()),payload=base64.b64encode(zlib.compress(a.tobytes())).decode())


def embeddings(name,pair,words,write):
    if write:
        data = [encode(x,words) for x in pair]
        retain(name,data,True)
    data = json.loads((ROOT/name).read_bytes())
    assert [d['alias'] for d in data]==list(pair)
    result = []
    for d in data:
        b = zlib.decompress(base64.b64decode(d['payload']))
        assert digest(b)==d['pin'] and MODEL[d['alias']][1]==d['snapshot']
        a = np.frombuffer(b,dtype='<f4').reshape(d['shape']).astype(float)
        assert len(a)==len(words)
        result.append(a@a[:D].T)
    return result


def develop(S,R):
    a,b = S[:D],R[:D]
    # Construction 73, validation 64. Blind sender order even in development.
    rng = np.random.default_rng(92085)
    def split(lo,hi):
        truth = rng.permutation(hi-lo)
        return R[lo:hi],S[lo:hi][truth],truth
    src,val = split(D,D+73),split(D+73,D+137)
    calibration = {}
    tasks = {}
    for model in K.MODES:
        datasets = [(Frame(a,b,x,model),s,y) for x,s,y in (src,val)]
        f,s,y = datasets[0]
        residual = s-f.x[y]
        sigma = float(np.sqrt(np.mean((residual@f.inv)*residual)))
        for q,_,_ in datasets:
            q.sigma = max(sigma,.001)
        test = run(f,lambda w:ask(s,w),len(y),'noise')
        h,e = outcome(test,y)
        calibration[model]=[f.sigma,int(h.sum()),e]
        tasks[model] = datasets
    pick = max(K.MODES,key=lambda m:(calibration[m][1],-calibration[m][2]))
    results = {}
    for method in SEARCH:
        results[method] = train(*tasks[pick],method)
    return dict(model=pick,calibration=calibration,search=results)


def program(record):
    return envelope(POLICY,record,[transition({},record,'compose',0)],'before transfer')


def verify_sources():
    files = ['kauri.py','audit_kauri.py','kauri.sh','KAURI_TEST.md']
    return {x:digest((ROOT/x).read_bytes()) for x in files}


def learn(words,write):
    s,r = embeddings('kauri_development.json','AB',words[:265],write)
    data = develop(s,r)
    data.update(code=verify_sources(),archive=digest((ROOT/'kauri_development.json').read_bytes()),
                versions={k:version(k) for k in ('torch','numpy','scipy','sentence-transformers','transformers')})
    for name,z in data['search'].items():
        print(name,z['winner'],z['chain'],selected(z),flush=True)
    pin = retain('kauri.holo',program(data),write)
    assert open_record(program(data),pin,POLICY)==data
    if write:
        retain('kauri_development_cost.json',meter(),True)
    return data,pin


def branch(s,t,y,k):
    # Post-score only. Compare questions on the exact same two messages.
    prefix = np.ones(len(s),bool)
    for step in range(N-1):
        prefix &= (t[:,step]==t[k,step]).all(1)
        other = np.flatnonzero(prefix & (y[:,step]!=y[k,step]))
        prefix &= y[:,step]==y[k,step]
        same = prefix & (t[:,step+1]==t[k,step+1]).all(1)
        third = np.flatnonzero(same & (y[:,step+1]!=y[k,step+1]))
        for j in other:
            cmd = t[j,step+1]
            bits = ask(s,np.broadcast_to(cmd,(len(s),D+1)))
            for l in third:
                if bits[l]==bits[k]:
                    return [step,int(j),int(l)]
    return None


def lineage(live):
    if len(live['chain'])<2:
        return False
    child,parent = [live['ledger'][i] for i in live['chain'][:2]]
    return (child['cause'][0] in parent['exposed'] and
            parent['kept'] and child['kept'] and
            isinstance(child['tree'],list) and isinstance(parent['tree'],list) and
            set(child['signature']).isdisjoint(parent['signature']))


def gallery(a,b,r,s,truth,data):
    # Only this evaluator has identities, sender gallery or cross-target data.
    frames = {m:Frame(a,b,r,m) for m in K.MODES}
    for m,f in frames.items():
        f.sigma = data['calibration'][m][0]
    chosen = data['model']
    search = data['search']
    live = search['live']
    stats,trace = {},{}
    base = []
    def evaluate(tag,method,model=chosen,tree=None,source=s,freeze=False,ablate=None):
        count = 0
        def sensor(cmd):
            nonlocal count
            assert cmd.shape==(len(s),D+1) and cmd.dtype==np.float32
            count += 1
            assert count<=N
            return ask(source,cmd)
        pred,t,y,ll = run(frames[model],sensor,len(s),method,tree,freeze,ablate)
        assert count==N and np.isfinite(ll).all()
        hit = pred==truth
        for j in range(N):
            assert np.array_equal(y[:,j],ask(source,t[:,j]))
        stats[tag] = dict(score=int(hit.sum()),pred=pred.tolist(),
                          commands=digest(t.tobytes()),bits=np.packbits(y,axis=1).tolist())
        trace[tag] = hit
        return t,y

    for model in K.MODES:
        for method in METHODS:
            tag = method+'-'+model
            evaluate(tag,method,model)
            base.append(tag)
    def execute(tag,tree,**kw):
        return evaluate(tag,'tree' if tree else 'rawactive',tree=tree,**kw)

    win = selected(live)
    t,y = execute('live',win)
    for key in SEARCH[1:]:
        execute(key,selected(search[key]))
    base.extend(['single','flat'])
    # Give the strongest nonrecursive development program its own comparison.
    for mode in ('single','flat'):
        pool = search[mode]['ledger']
        if pool:
            best = max(pool,key=lambda q:(q['withheld'],q['correct'],-sum(q['loss'])))
            execute('best-'+mode,best['tree'])
            base.append('best-'+mode)
    execute('no-feedback',win,freeze=True)
    execute('wrong-target',win,source=np.roll(s,-1,axis=0))
    execute('wrong-refs',win,source=np.roll(s,1,axis=1))
    erase,parents = [],[]
    # Evaluate parents even if their program was subsequently abandoned.
    expanded = None
    for idx in reversed(live['chain']):
        item = live['ledger'][idx]
        if expanded is not None:
            parent = expanded
            erase.append('cut-'+str(idx))
            execute(erase[-1],item['tree'],ablate=(item['mutation'],parent,'delete'))
        expanded = K.expand(item['mutation'],expanded)
        assert expanded==item['tree']
        if idx!=live['winner']:
            parents.append('parent-'+str(idx))
            execute(parents[-1],expanded)
    assert expanded==win
    execute('inline',expanded)
    assert stats['inline']==stats['live']
    veto = parents+erase+['single','flat','delete','shuffle','no-feedback']+[
        name for name in base if name.startswith('best-')]
    # Each success needs an actual collision and a realizable opposite branch.
    raw = np.packbits(s>0,axis=1)
    equivalent = (raw[:,None,:]==raw[None,:,:]).all(2)
    np.fill_diagonal(equivalent,False)
    evidence = []
    for k in np.flatnonzero(trace['live']):
        aliases = np.flatnonzero(equivalent[k])
        split = None
        for j in aliases:
            reply = ask(np.broadcast_to(s[j],(N,D)),t[k])
            diff = np.flatnonzero(y[k]!=reply)
            if len(diff):
                split = [int(j),int(diff[0])]
                break
        fork = branch(s,t,y,k)
        missed = [tag for tag in veto if trace[tag][k]]
        qualifies = bool(lineage(live) and not missed and fork and split)
        evidence.append(dict(row=int(k),alias=split,branch=fork,also_solved=missed,
                             credit=qualifies,noise=bool(trace['wrong-target'][k])))
    return dict(arms=stats,truth=truth.tolist(),baselines=base,rescues=evidence,
                l0=len(np.unique(raw,axis=0)),raw=digest(raw.tobytes()),
                full_words=len(s),inductive_link=bool(lineage(live)))


def transfer(data,pin,words,write):
    output = dict(pin=pin,panels={})
    for n,(case,pair) in enumerate(zip(CONFIG['holdouts'],['CB','DA'],strict=True)):
        group = words[:128]+words[265+n*256:521+n*256]
        name = 'kauri_bank_'+pair+'.json'
        S,R = embeddings(name,pair,group,write)
        rng = np.random.default_rng(92081+n)
        reports = []
        for offset in (128,256):
            rp,sp = rng.permutation(128),rng.permutation(128)
            truth = np.argsort(rp)[sp]
            x = gallery(S[:128],R[:128],R[offset+rp],S[offset+sp],truth,data)
            reports.append(x)
            print(case,offset,x['arms']['live']['score'],x['l0'],flush=True)
        output['panels'][case]=dict(archive=digest((ROOT/name).read_bytes()),reports=reports)
    return output


def aggregate(output,data,cost):
    rows = {}
    proposals = sum(6*len(z['ledger']) for z in data['search'].values())
    for case,d in output['panels'].items():
        reports = d['reports']
        totals = {k:sum(g['arms'][k]['score'] for g in reports) for k in reports[0]['arms']}
        best = max(reports[0]['baselines'],key=totals.get)
        rescues = [r for g in reports for r in g['rescues'] if r['credit']]
        costs = dict(zip(CONFIG['caps'],[4096,4096*(D+1)*4,137,proposals,cost],strict=True))
        assert list(costs)==['reply bits','reverse bytes','development messages',
                             'program evaluations','process CPU seconds']
        valid = all(g['l0']<128 for g in reports)
        rows[case] = dict(candidate=dict(value=totals['live'],costs=costs),
                          baseline=dict(value=totals[best],costs=costs),signal=len(rescues),
                          noise=sum(r['noise'] for r in rescues),uncertainty=0,valid=valid)
        print(case,best,totals[best],totals['live'],len(rescues),valid,flush=True)
    return dict(plan_sha256=digest(PLAN.read_bytes()),trials=['kauri-92080'],rows=rows)


def smoke():
    # No real identities or embeddings. Test serialization, controls and scoring.
    rng = np.random.default_rng(15)
    def dummy():
        z = K.norm(rng.normal(size=(265,64)))
        return z@z[:128].T
    s,r = dummy(),dummy()
    K.BUDGET = 5
    rec = develop(s,r)
    seal = program(rec)
    assert open_record(seal,digest(seal),POLICY)==rec
    rx = gallery(s[:D],r[:D],r[D:D+20],s[D:D+20],np.arange(20),rec)
    assert len(pack(rx))>0
    assert len(vocabulary())==777
    print('dummy round trip OK')
    from sentence_transformers import SentenceTransformer
    print(SentenceTransformer.__name__)


def main(mode):
    if mode=='smoke':
        return smoke()
    assert mode in ('learn','run','check')
    words = vocabulary()
    if mode=='learn':
        learn(words,True)
        return
    write = mode=='run'
    # Relearn from all old observations before any unseen query, with no
    # loaded parent files. This checks equality with the public seal.
    data,pin = learn(words,False)
    recompile_cost = meter()
    reports = transfer(data,pin,words,write)
    retain('kauri_results.json',reports,write)
    elapsed = meter()
    if write:
        retain('kauri_cost.json',dict(recompile=recompile_cost,total=elapsed),True)
    total = json.loads((ROOT/'kauri_cost.json').read_bytes())['total']['cpu']
    total += json.loads((ROOT/'kauri_development_cost.json').read_bytes())['cpu']
    pairs = aggregate(reports,data,total)
    retain('kauri_pairs.json',pairs,write)
    print(mode,'verified',meter(),flush=True)


if __name__=='__main__':
    assert __debug__
    main(sys.argv[1])
