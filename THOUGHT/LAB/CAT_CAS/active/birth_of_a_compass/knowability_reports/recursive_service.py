"""Compute complete population histograms with no identity shared between transactions.

FRAME: readout
OFF-FRAME: anonymous joint dispatcher tests learned from local measurements
CARRIER: catalytic_tape
REPRO: python3 -B audit_recursive_protocol.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, testing whether a retained observation causes a second language expansion
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim
"""
from collections import Counter
from itertools import product
from random import Random
from protocol_service import maps,rings,carry,inverse,spectrum
from protocol_language import execute

ALPHABET = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/'
FAMILIES = [('ring5',471501),('grid7',471702),('layer5',471503)]


def setup(kind,seed,j):
    rng = Random(seed*1000+j)
    settings = [rng.randrange(8) for _ in range(4)]
    flip = rng.randrange(2)
    def pair():
        if kind=='training':
            return rings(rng,30,3),rings(rng,30,3)
        return maps(kind,rng)
    bank = [[pair() for _ in range(4)] for _ in range(4)]
    return settings,flip,bank


def local_spectrum(replicas,w):
    # Byte digits count cycles by replica and length. Even for four
    # identity actions there are at most 4*55 cycles in a single digit.
    value = 0
    for j,(x,y) in enumerate(replicas):
        table = {'X':x,'Y':y,'x':inverse(x),'y':inverse(y)}
        v = list(range(len(x)))
        for letter in w:
            v = [table[letter][k] for k in v]
        for size in spectrum(v):
            value += 1 << (8*(56*j+size))
    return value


class Rack:
    def __init__(self,kind,seed,j,parent):
        self.secret,self.flip,self.bank = setup(kind,seed,j)
        self.w = execute(parent,'X','Y')
        self.spectra = {}
        self.histograms = {}

    def value(self,i,count,bit):
        key = i,count,bit
        if key not in self.spectra:
            w = self.w*abs(count)
            if count<0:
                w = w[::-1].swapcase()
            self.spectra[key] = local_spectrum(self.bank[i],w.swapcase() if bit else w)
        return self.spectra[key]

    def pilot(self,i,j):
        return len({self.value(i,1,0),self.value(i,1,int(j==self.secret[i]))})

    def compare(self,word,negative):
        latch = {}
        power = [0]*4
        for sign,i,j in word:
            assert 0<=i<4 and 0<=j<8 and sign in (-1,1)
            assert latch.setdefault(i,j)==j
            power[i] += sign
        tag = tuple((n,latch.get(i)==self.secret[i]) for i,n in enumerate(power))
        if tag not in self.histograms:
            hist = [Counter(),Counter()]
            for bits in product(range(2),repeat=4):
                z = sum(self.value(i,n,int(vary and bits[i]))
                        for i,(n,vary) in enumerate(tag))
                hist[sum(bits)%2][z] += 1
            self.histograms[tag] = [hist[0],hist[1]]
        refs = self.histograms[tag]
        endpoints = [refs[self.flip],refs[1-self.flip]]
        if negative:
            refs = refs[::-1]
        ids = (48,217) if negative else (9,73)
        labels = carry(bytes(ids[int(x!=refs[0])] for x in refs+endpoints))
        if labels[0]==labels[1]:
            assert len(set(labels))==1
            return None
        assert sorted(labels[:2])==sorted(labels[2:])
        return labels[:2].index(labels[2]) ^ int(negative)


class Interface:
    def __init__(self,rack,mode='live',seed=0,j=0):
        self.rack,self.mode = rack,mode
        self.receipts = {}
        self.calls = []
        self.joints = []
        self.address = [list(range(8)) for _ in range(4)]
        if mode=='shuffle':
            rng = Random(1000000000+1000*seed+j)
            for row in self.address:
                rng.shuffle(row)

    def read(self,i,j):
        if (i,j) not in self.receipts:
            answer = self.rack.pilot(i,self.address[i][j])
            code = (131 if self.mode=='rename' else 29)
            raw = carry(bytes([code,code+answer-1]))
            seen = 1 if self.mode=='erase' else len(set(raw))
            self.calls.append([i,j,seen])
            self.receipts[i,j] = seen
        return self.receipts[i,j]

    def compare(self,word):
        if len(self.joints)>=640:
            raise ValueError('joint budget')
        verdict = self.rack.compare(word,self.mode=='rename')
        recipe = ''.join(ALPHABET[32*(s<0)+8*i+j] for s,i,j in word)
        self.joints.append(recipe+('?' if verdict is None else str(verdict)))
        return verdict

    def api(self):
        return self.read,self.compare

    def log(self):
        return dict(p=self.calls,q=self.joints)


def direct(api):
    chosen = []
    for i in range(4):
        for j in range(8):
            if api.read(i,j)>1:
                chosen.append((1,i,j))
                break
        else:
            return None
    return api.compare(chosen)


def blind(api,seed,j):
    guesses = list(product(range(8),repeat=4))
    Random(2000000000+1000*seed+j).shuffle(guesses)
    for g in guesses[:640]:
        hit = api.compare([(1,i,v) for i,v in enumerate(g)])
        if hit is not None:
            return hit
    return None
