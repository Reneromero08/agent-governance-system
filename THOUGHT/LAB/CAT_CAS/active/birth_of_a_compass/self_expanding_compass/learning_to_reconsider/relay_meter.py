"""A simulated binary meter with borrowed bits and a reversible preparation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_relay.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, compose reversible preparations at a certified observation limit
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite simulated relays with a supplied source coupling
"""
from collections import Counter
from hashlib import sha256
from importlib.util import module_from_spec,spec_from_file_location
from random import Random
import sys

from archive import HERE,check,source

PINS = {
    '../../instrument_invention/device.py':'a681853fc583b85d6a6cb7ee1331773e59adab14341b0796f2803d3bf4e6d778',
    '../../instrument_invention/search.py':'e2cf14a7d84d075670e5d2975c45319fae4d4a4f1994a0b11a151ff6e00773f5',
    '../../blind_geometry/world.py':'7c95d42682c6d04522bc6428b9a9d150a780847c010f9b325f43d41ea9b9e298',
}
check(source(*PINS)==PINS,'Reversible instrument changed')


def module(name,path):
    spec = spec_from_file_location(name,HERE/path)
    lib = module_from_spec(spec)
    spec.loader.exec_module(lib)
    return lib


def primitives():
    path = sys.path.copy()
    old = sys.modules.get('world')
    try:
        sys.modules['world'] = module('relay_world','../../blind_geometry/world.py')
        return module('relay_device','../../instrument_invention/device.py')
    finally:
        sys.path[:] = path
        if old is None:
            sys.modules.pop('world')
        else:
            sys.modules['world'] = old


device = primitives()
previous = module('relay_search','../../instrument_invention/search.py')
IDENTITY = tuple(range(4))


class Relay:
    """Anonymous buttons. Only probe and the public names go to synthesis."""

    def __init__(self,k,seed,kind='open'):
        check(1<=k<=6 and kind in ('open','closed','fork','offset'),'Unsupported fixture')
        self.k = k
        # Bits 0 and 1 are input and meter. The remaining bits are borrowed.
        # In the fork one spare register has a path out but no path in.
        end = k+1-int(kind=='fork')
        check(end>=2,'Empty path')
        wires = [(int(kind!='closed'),2)]
        wires += [(1<<(i-1),i) for i in range(3,end+1)]
        wires += [(1<<end,1),(0,1),(0,2)]
        if kind=='fork':
            wires.append((1<<(k+1),1))
        Random(seed).shuffle(wires)
        self.wires = wires
        self.size = 4<<k
        self.ops = [device.button(a,b,self.size) for a,b in wires]
        self.names = tuple(range(len(wires)))
        self.tape = device.Tape(2,{(0,):0,(1,):1})
        self.pre,self.post,self.trace = sha256(),sha256(),sha256()
        self.counts = Counter()
        self.offset = int(kind=='offset')

    def run(self,x,y,r,word,tag,required):
        start = x | (y<<1) | (r<<2)
        z,disturbed = start,False
        for b in word:
            z = self.ops[b][z]
            disturbed |= (z>>2)!=r
        clean = (z>>2)==r and (z&1)==x
        check(not required or clean,'Dirty relay at measurement')
        bit = self.tape.read(((z>>1)&1)^self.offset,IDENTITY,tag)
        for b in reversed(word):
            z = self.ops[b][z]
        check(z==start,'Uncompute failed')
        self.pre.update(bytes([start]))
        self.post.update(bytes([z]))
        self.counts[tag+'_reads'] += 1
        self.counts[tag+'_pulses'] += 2*len(word)
        self.counts[tag+'_disturbed'] += int(disturbed)
        return clean,bit

    def probe(self,word):
        # Four known fixtures, aggregated over every initial register.
        clean,answers = True,[]
        for j in range(4):
            row = set()
            for r in range(1<<self.k):
                ok,bit = self.run(j>>1,j&1,r,word,'cal',False)
                clean &= ok
                row.add(bit)
            answers.append(tuple(sorted(row)))
        reply = clean,tuple(answers)
        self.trace.update(repr((word,reply)).encode('ascii'))
        return reply

    def live(self,x,y,r,word):
        return self.run(x,y,r,word,'live',True)[1]

    def audit(self):
        check(self.pre.digest()==self.post.digest(),'Mismatched loan')
        return dict(pre=self.pre.hexdigest(),post=self.post.hexdigest(),work=dict(self.counts),
                    transcript=self.trace.hexdigest(),tape=self.tape.receipt())
