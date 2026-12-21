"""Anonymous dispatcher service and preassigned comparison arms.

FRAME: readout
OFF-FRAME: identifying anonymous dispatcher configurations by opaque response equality
CARRIER: catalytic_tape
REPRO: python3 -B audit_protocol_language.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesizing transferable instruments across noncommuting protocols
BRANCH_STATUS: OPEN
OFF_MOONSHOT: deterministic software services, no hardware claim
"""
from itertools import product
from math import gcd
from random import Random
from hashlib import sha256

FAMILIES = [('ring5',460501,5),('grid7',460702,7),('layer5',460503,5)]
ARMS = ('live','deletion','legacy','commutator','shortlex','single','fresh','rename')


def shuffle(rng,items):
    v = list(items)
    rng.shuffle(v)
    return v


def rotate(v,ring):
    for a,b in zip(ring,ring[1:]+ring[:1]):
        v[a] = b


def rings(rng,n,m):
    v = list(range(n))
    points = shuffle(rng,v)
    for i in range(0,n,m):
        rotate(v,points[i:i+m])
    return v


def training():
    rng = Random(460300)
    return [(rings(rng,30,3),rings(rng,30,3)) for _ in range(32)]


def maps(kind,rng):
    if kind=='ring5':
        return rings(rng,35,5),rings(rng,35,5)
    if kind=='grid7':
        a,b = list(range(49)),list(range(49))
        for i in range(7):
            rotate(a,shuffle(rng,range(7*i,7*i+7)))
        for i in range(7):
            rotate(b,shuffle(rng,range(i,49,7)))
        return a,b
    assert kind=='layer5'
    a,b = list(range(55)),list(range(55))
    for i in range(5):
        row = shuffle(rng,range(i*11,i*11+11))
        rotate(a,row[:5])
        rotate(a,row[5:10])
    slots = [shuffle(rng,range(i*11,i*11+11)) for i in range(5)]
    for col in zip(*slots):
        rotate(b,col)
    return a,b


def setup(kind,seed,m,j):
    rng = Random(seed*1000+j)
    channels = [maps(kind,rng) for _ in range(4)]
    ref,blind = (shuffle(rng,range(16)) for _ in range(2))
    units = [v for v in range(1,m) if gcd(v,m)==1]
    binds = [shuffle(Random(10000*seed+10*j+c),product(units,repeat=2))[:8]
             for c in range(4)]
    return channels,ref,blind,binds


def reduced():
    for n in range(1,7):
        for t in product('XYxy',repeat=n):
            if all(x.swapcase()!=y for x,y in zip(t,t[1:])):
                yield ''.join(t)


def choices(seed,j,words):
    mixed = [w for w in words if len(set(w.upper()))==2]
    pool = [w for w in mixed if len(w)==6]
    short = [w for w in mixed if sum(x!=y for x,y in zip(w,w[1:]))>=2][:8]
    rng = Random(1000*seed+j+9000000000)
    fresh = [[rng.choice(pool) for _ in range(8)] for _ in range(4)]
    return dict(commutator=[['XYxy']*8]*4,shortlex=[short]*4,
                single=[[fresh[0][0]]*8]*4,fresh=fresh)


def inverse(v):
    out = [0]*len(v)
    for i,j in enumerate(v):
        out[j] = i
    return out


def spectrum(t):
    seen = set()
    sizes = []
    for i in range(len(t)):
        if i not in seen:
            k = 0
            while i not in seen:
                seen.add(i)
                i = t[i]
                k += 1
            sizes.append(k)
    return tuple(sorted(sizes))


class Channel:
    def __init__(self,pair):
        a,b = pair
        self.table = dict(X=a,Y=b,x=inverse(a),y=inverse(b))
        self.cache = {}

    def split(self,word):
        if word not in self.cache:
            ans = []
            for w in (word,word.swapcase()):
                state = list(range(len(self.table['X'])))
                for c in w:
                    state = list(map(self.table[c].__getitem__,state))
                ans.append(spectrum(state))
            self.cache[word] = int(ans[0]!=ans[1])
        return self.cache[word]


def carry(data):
    old = bytes([213])*len(data)
    tape = bytearray(old)
    for i,x in enumerate(data):
        tape[i] ^= x
    raw = bytes(x^y for x,y in zip(tape,old))
    for i,x in enumerate(raw):
        tape[i] ^= x
    if sha256(tape).digest()!=sha256(old).digest() or raw!=data:
        raise ValueError('bad tape restoration')
    return raw


def training_reader(pairs,reverse):
    log = []

    def query(w):
        mask = sum(p.split(w)<<i for i,p in enumerate(pairs))
        log.append([w,mask])
        # Column-local intern IDs, with an independent renaming control.
        data = []
        for i in range(len(pairs)):
            bit = (mask>>i)&1
            data.extend((73+bit,73) if reverse else (41,41+bit))
        z = carry(bytes(data))
        return list(zip(z[::2],z[1::2]))
    return query,log


def reader(channels,ref,blind,reverse):
    order = ref[::-1] if reverse else ref
    log = [[] for _ in channels]

    def read(c,w):
        split = channels[c].split(w)
        # Fresh opaque numbering relative to first occurrence in this
        # column. Names never encode an absolute configuration bit.
        ids = (181,49) if reverse else (29,113)
        raw = carry(bytes(ids[split*((x^order[0])>>c&1)] for x in order+blind))
        ref_ids,test_ids = raw[:16],raw[16:]
        actual = (ref_ids[::-1] if reverse else ref_ids)+test_ids
        mask = sum(int(x!=actual[0])<<i for i,x in enumerate(actual))
        log[c].append([w,mask])
        return ref_ids,test_ids
    return read,log
