"""One learner. The only observations are answers on complete words.

FRAME: readout
OFF-FRAME: prediction on an opaque strict text decoding service
CARRIER: catalytic_tape
REPRO: python3 -B audit_glyph.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating reusable tests from paid corrections
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model, no hardware claim
"""
class Unknown(Exception):
    pass


class Learner:
    def __init__(self,letters,mode,query):
        self.letters = letters
        self.mode = mode
        self.query = query
        self.cache = {}
        self.reps = [b'']
        self.tree = []
        self.root = 0
        self.events = []
        self.index = -1
        self.lookups = 0
        self.extras = []
        self.initial = self.bit(b'') if mode!='literal' else 0

    def bit(self,w):
        if w not in self.cache:
            if self.mode=='passive' and self.index>=0:
                raise Unknown
            y = self.query(w)
            self.extras.append((self.index,w.hex(),y))
            self.cache[w] = y
        return self.cache[w]

    def route(self,w,buy=False):
        # Negative pointers are tests. Leaves are indexes of representatives.
        pos = self.root
        while pos<0:
            self.lookups += 1
            test,left,right,old = self.tree[~pos]
            key = w+test
            value = self.bit(key) if buy else self.cache.get(key,old)
            pos = right if value else left
        return pos

    def path(self,w,buy=False):
        walk = [0]
        for c in w:
            walk.append(self.route(self.reps[walk[-1]]+bytes([c]),buy))
        return walk

    def output(self,i):
        return self.cache.get(self.reps[i],self.initial)

    def forecast(self,w):
        if w in self.cache:
            return self.cache[w]
        return self.output(self.path(w)[-1])

    def add(self,i,new,test,parent):
        old = self.reps[i]
        assert self.route(new,True)==self.route(old,True)==i
        a,b = self.bit(old+test),self.bit(new+test)
        assert a!=b
        j = len(self.reps)
        slot = ~len(self.tree)
        if self.root==i:
            self.root = slot
        else:
            hits = [(row,k) for row in self.tree for k in (1,2) if row[k]==i]
            (row,k), = hits
            row[k] = slot
        self.tree.append([test,j if a else i,i if a else j,a])
        self.reps.append(new)
        self.events.append(dict(at=self.index,old=old.hex(),new=new.hex(),
                                test=test.hex(),parent=parent,
                                bits=[a,b],spent=len(self.extras)))
        if self.mode=='eager':
            for rep in self.reps:
                for c in self.letters:
                    self.route(rep+bytes([c]),True)

    def pull(self,w,walk):
        # Compare the actual prefix with its one-step substitution.
        for k,c in enumerate(w):
            actual = w[:k+1]
            x = self.route(actual,True)
            if x==walk[k+1]:
                continue
            proposed = self.reps[walk[k]]+bytes([c])
            pos = self.root
            while pos<0:
                test,left,right,_ = self.tree[~pos]
                a,b = self.bit(actual+test),self.bit(proposed+test)
                if a!=b:
                    self.add(walk[k],w[:k],bytes([c])+test,~pos)
                    return
                pos = right if a else left
            raise AssertionError('separated leaves need a discriminator')
        raise AssertionError('unexplained forecast')

    def direct(self,w,walk,y):
        lo,hi = 0,len(w)
        while hi-lo>1:
            mid = (lo+hi)//2
            if self.bit(self.reps[walk[mid]]+w[mid:])==y:
                lo = mid
            else:
                hi = mid
        self.add(walk[hi],self.reps[walk[lo]]+w[lo:hi],w[hi:],None)

    def observe(self,index,w,y,wrong):
        self.index = index
        assert self.cache.get(w,y)==y
        self.cache[w] = y
        if self.mode=='literal' or not wrong:
            return
        try:
            if not self.tree:
                self.add(0,w,b'',None)
            while True:
                walk = self.path(w,True)
                if self.output(walk[-1])==y:
                    return
                if self.mode=='direct':
                    self.direct(w,walk,y)
                else:
                    self.pull(w,walk)
        except Unknown:
            assert self.mode=='passive'

    def machine(self):
        return dict(outputs=[self.output(i) for i in range(len(self.reps))],
                    transitions=[[self.route(r+bytes([c])) for c in self.letters]
                                 for r in self.reps])
