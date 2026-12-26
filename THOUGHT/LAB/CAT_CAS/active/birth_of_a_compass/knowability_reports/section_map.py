"""Read a frozen forecast directly, without the sender, original weights or gradients.

FRAME: readout
OFF-FRAME: blind forecasts of measured CatOS V4 interventions on archived releases
CARRIER: software_orbit
REPRO: bash section.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover shared experimental coordinates from consequences alone
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software responses, supplied hypothesis classes, no installed changes
"""
import base64
from hashlib import sha256
import json
import math
from pathlib import Path
import struct
import sys
import zlib

HOME = Path(__file__).resolve().parent


def data(name):
    return json.loads((HOME/name).read_bytes())


def values(item):
    dtype,shape,body = item
    assert dtype in ('<f8','<i8')
    count = math.prod(shape)
    return struct.unpack('<'+str(count)+('d' if dtype=='<f8' else 'q'),
                         zlib.decompress(base64.b64decode(body)))


def chunks(mask):
    return [j for j in range(mask.bit_length()) if mask>>j&1]


def bitmask(bits):
    return sum(int(x)<<i for i,x in enumerate(bits))


def historical():
    panels = data('recast_records.json')['panels']
    return {c['seed']:c['issued']['responses'] for p in panels.values() for c in p['cases']}


class Instrument:
    def __init__(self,t,model):
        self.name = model['elected']
        r = model['rules'][self.name]
        self.n = len(t['inputs'])
        self.p = len(t['outputs'])
        self.fixed = 0
        self.axes = []
        self.trees = []
        self.nearest = None
        if 'value' in r:
            self.fixed = sum(1<<t['outputs'][i] for i in chunks(r['value']))
            return
        if 'neighbors' in r:
            old = historical()[t['seed']]
            rows = [(int(x,16),y) for x,y in old.items()]
            rows += [(int(x,16),y) for x,y in zip(t['fresh'],t['observed'],strict=True)]
            self.nearest = [rows[j] for j in t['order']]
            return
        self.fixed = sum(1<<t['outputs'][i] for i in chunks(bitmask(r['base'])))
        if 'nodes' in r:
            a = values(r['nodes'])
            start = 0
            for size in r['size']:
                tree = []
                for i in range(start,start+4*size,4):
                    f,l,b,y = a[i:i+4]
                    tree.append((t['inputs'][f] if l>=0 else None,l,b,
                                 sum(1<<t['outputs'][j] for j in chunks(y))))
                start += 4*size
                self.trees.append(tree)
            assert start==len(a)
        else:
            for axis in r['cuts']:
                h = [(1<<j,v) for j,v in zip(t['inputs'],values(axis['normal']),strict=True) if v]
                bounds = [(t['outputs'][j],s,-b) for (j,s),b in zip(axis['group'],axis['bias'],strict=True)]
                self.axes.append((h,bounds))

    def predict(self,x,verbose=False):
        if not 0<=x<(1<<self.n):
            raise ValueError('mask outside changed-entry count')
        if self.nearest is not None:
            return min(self.nearest,key=lambda item:(x^item[0]).bit_count())[1]
        mask = self.fixed
        if self.trees:
            votes = [0]*self.p
            for tree in self.trees:
                i = 0
                while tree[i][0] is not None:
                    j,l,b,_ = tree[i]
                    i = b if x>>j&1 else l
                for j in chunks(tree[i][3]):
                    votes[j] += 1
            mask |= bitmask([2*v>len(self.trees) for v in votes])
        for i,(h,bounds) in enumerate(self.axes):
            z = math.fsum(v if x&bit else -v for bit,v in h)
            for row,s,limit in bounds:
                fail = s*(z-limit)>0
                mask |= int(fail)<<row
                if verbose:
                    print('direction',i,'row',row,'test for success',round(z,6),
                          '<=' if s==1 else '>=',round(limit,6),'FAIL' if fail else 'pass')
        return mask


def load():
    raw = (HOME/'section_models.bin').read_bytes()
    draw = data('section_draw.json')
    assert sha256(raw).hexdigest()==draw['models']
    buf = (HOME/'section_calibration.json').read_bytes()
    assert sha256(buf).hexdigest()==draw['calibration']
    return {t['seed']:Instrument(t,m['model']) for t,m in
            zip(json.loads(buf)['cases'],json.loads(zlib.decompress(raw)),strict=True)}


def main():
    assert __debug__
    instruments = load()
    if len(sys.argv)==3:
        sender,x = [int(v,0) for v in sys.argv[1:]]
        rule = instruments[sender]
        print('sender',sender,'learned rule',rule.name)
        y = rule.predict(x,True)
        print('predicted failing inputs',chunks(y))
        return
    assert len(sys.argv)==1
    cases = data('section_forecasts.json')['cases']
    for c in cases:
        reader = instruments[c['seed']]
        out = [reader.predict(int(x,16)) for x in c['actions']]
        assert out==c['predictions']['candidate']
        print(c['seed'],reader.name,len(reader.axes),'directions,',
              sum(len(g)>1 for h,g in reader.axes),'shared,',len(out),'forecasts matched')


if __name__=='__main__':
    main()
