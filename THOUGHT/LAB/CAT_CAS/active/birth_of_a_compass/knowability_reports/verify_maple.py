"""Independent evaluation of the sealed decision function. No learner imports.

FRAME: readout
OFF-FRAME: verification of archived retrieval predictions
CARRIER: catalytic_tape
REPRO: python3 -B verify_maple.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 check transfer, support necessity and control denominators
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed support, software embeddings
"""
import base64
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import zlib
import numpy as np

ROOT = Path(__file__).resolve().parent


def read(filename):
    return json.loads((ROOT/filename).read_bytes())


def profile(archive):
    buf = zlib.decompress(base64.b64decode(archive['payload']))
    assert sha256(buf).hexdigest()==archive['pin']
    x = np.frombuffer(buf,dtype='<f4').reshape(archive['shape']).astype(float)
    return np.einsum('ij,kj->ik',x[128:],x[:128],optimize=False)


def eval_one(expr,env):
    if isinstance(expr,str):
        return env[expr]
    args = []
    for child in expr[1:]:
        x = eval_one(child,env)
        args.append(x/max(np.sqrt(sum(x*x)),1.e-12))
    ops = {'center':lambda a:a-a.mean(),'sign':np.sign,'square':np.square,
           'positive':abs,'add':np.add,'sub':np.subtract,'mul':np.multiply}
    return ops[expr[0]](*args)


def verify():
    panels = []
    result = read('maple_results.json')
    assert result['seal']==sha256((ROOT/'maple.holo').read_bytes()).hexdigest()
    d = read('maple.holo')['geometry']['coordinates']['policy']['live']
    expr = d['best']['tree']
    boundary,negate = d['best']['cut']
    permutation = np.random.default_rng(94081).permutation(8).tolist()
    slots = ['s'+str(permutation.index(j)) for j in range(2)]
    assert sorted(slots)==d['reads']==d['support']
    for n,(name,r) in enumerate(sorted(result['banks'].items())):
        archive = 'maple_'+('CB','DA')[n]+'.json'
        assert sha256((ROOT/archive).read_bytes()).hexdigest()==r['archive']
        raw = list(map(profile,read(archive)))
        order = np.random.default_rng(94082+n).permutation(16384)
        def decode(k):
            x = np.unpackbits(np.frombuffer(bytes.fromhex(r['packed'][k]),np.uint8))
            return x[np.argsort(order)].reshape(64,2,2,2,32)
        truth = decode('truth')
        grid = np.eye(2,dtype=int)
        assert (truth==grid[None,:,:,None,None]).all()
        for channel in range(8):
            assert (truth.reshape(64,*([2]*8)).sum(axis=tuple(
                j+1 for j in range(8) if j!=channel))==64).all()
        scores = np.empty((64,2,2))
        direct = np.empty_like(scores)
        guesses = np.empty((64,2,2),dtype=bool)
        for h,i,j in product(range(64),range(2),range(2)):
            env = {k:raw[f][14*h+q]-d['means'][k] for f,(k,q) in enumerate(zip(slots,[i,j]))}
            scores[h,i,j] = eval_one(expr,env).mean()
            guesses[h,i,j] = (scores[h,i,j]>boundary)^negate
            a,b = [x[14*h+q]-x[14*h+q].mean() for x,q in zip(raw,[i,j])]
            direct[h,i,j] = np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b))
        rule = read('maple.holo')['geometry']['coordinates']['policy']['center']
        assert rule['reads']==sorted(slots)
        t,rev = rule['cut']
        assert (decode('center')==((direct>t)^rev)[:,:,:,None,None]).all()
        for method,z in [('live',scores),('center',direct)]:
            pos,neg = z[:,grid==1],z[:,grid==0]
            delta = pos.ravel()[:,None]-neg.ravel()
            print(name,method,'strict ordering / ties',int((delta>0).sum()),int((delta==0).sum()),
                  'medians',np.median(pos),np.median(neg),
                  'ordered quartets',int((pos.min(1)>neg.max(1)).sum()))
        panels.append(scores)
        assert (decode('live')==guesses[:,:,:,None,None]).all()
        assert (decode('sham')==guesses[:,:,None,:,None]).all()
        assert (decode('sham')==truth).sum()==8192
        hit = guesses==grid
        assert hit.sum()==r['scores']['live']
        for axis in [1,2]:
            total = sum((np.take(guesses,[bit],axis=axis)==grid).sum() for bit in (0,1))
            assert total==256
        for key,count in r['scores'].items():
            other = decode(key)==truth
            assert other.sum()==64*count
            live = decode('live')==truth
            assert r['delta'][key]==[(live&~other).sum()/64,(other&~live).sum()/64]
        print(name,'correct',hit.sum(),'per bundle histogram 0..4',
              np.bincount(hit.sum((1,2)),minlength=5).tolist(),
              'matching vs mismatched hits',hit[:,grid==1].sum(),hit[:,grid==0].sum())


    return panels,boundary


if __name__=='__main__':
    assert __debug__
    verify()
