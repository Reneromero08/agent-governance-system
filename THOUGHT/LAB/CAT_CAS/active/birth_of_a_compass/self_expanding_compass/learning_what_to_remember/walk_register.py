"""A reversible 32-bit walk register and a matched ordinary reference.

FRAME: bridge
CONSTRUCTION INPUTS: externally lent four bytes, public offset and draw count
VERIFICATION INPUTS: post-use byte equality, ordinary stream and formal inverse law
CARRIER: catalytic_tape
REPRO: python -B run_borrow.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, distinguish crossing an observation boundary from restoring a borrowed register
BRANCH_STATUS: OPEN
OFF_MOONSHOT: historical synthetic graph controls and a self-reported register meter and a reversible sampler
"""
from contextlib import contextmanager
from hashlib import sha256
from evidence import check

MASK = (1<<32)-1
WORDS = (0,0x243F6A88,0x85A308D3)


class Stream:
    # This is a software model. Statistics and hashing live in the
    # harness. The algorithm needs a counter to reverse a variable run.
    def __init__(self):
        self.trace = sha256()
        self.draws = self.uses = self.reversed = 0

    def observe(self,word):
        self.trace.update(word.to_bytes(4,'little'))
        self.draws += 1
        return word

    def report(self):
        return [self.uses,self.draws,self.reversed,self.trace.hexdigest()]


class Borrowed(Stream):
    def __init__(self,data):
        super().__init__()
        check(type(data) is bytearray and len(data)==4,'Expected four borrowed bytes')
        self.data = data
        self.busy = False

    def read(self):
        return int.from_bytes(self.data,'little')

    def write(self,x):
        self.data[:] = (x&MASK).to_bytes(4,'little')

    @contextmanager
    def session(self,offset):
        check(not self.busy and 0<=offset<=MASK,'Nested or illegal loan')
        self.busy = True
        self.uses += 1
        before = sha256(self.data).digest()
        self.write(self.read()+offset)
        count = 0
        active = True
        def draw():
            nonlocal count
            check(active and self.busy,'Closed loan')
            self.write(self.read()*1664525+1013904223)
            count += 1
            return self.observe(self.read())
        try:
            yield draw
        finally:
            active = False
            for _ in range(count):
                self.write(self.read()*4276115653+634785765)
            self.reversed += count
            self.write(self.read()-offset)
            self.busy = False
            check(sha256(self.data).digest()==before,'Restoration failure')


class Ordinary(Stream):
    def __init__(self,seed):
        super().__init__()
        self.seed = seed

    @contextmanager
    def session(self,offset):
        self.uses += 1
        value = (self.seed+offset)&MASK
        def draw():
            nonlocal value
            value = (value*1664525+1013904223)&MASK
            return self.observe(value)
        yield draw


def stream(word,ordinary=False):
    raw = bytearray(word.to_bytes(4,'little'))
    sampler = Ordinary(word) if ordinary else Borrowed(raw)
    def finish():
        check(int.from_bytes(raw,'little')==word and
              sampler.reversed==(0 if ordinary else sampler.draws),'Unpaid loan')
        return sampler.report()
    return sampler,finish


def matched(a,b):
    return a[:2]==b[:2] and a[3]==b[3]


def controls():
    cases = 0
    class Exit(Exception):
        pass
    for word in (*WORDS,1,MASK):
        for salt in (0,1,MASK,17081):
            for length in (0,1,7,59,257):
                a,end = stream(word)
                b,done = stream(word,True)
                try:
                    with a.session(salt) as first,b.session(salt) as second:
                        for _ in range(length):
                            check(first()==second(),'Different stream')
                        raise Exit
                except Exit:
                    pass
                check(matched(end(),done()),'Interrupted stream')
                cases += 1
    return cases
