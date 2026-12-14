"""Recover the paid word from a residual index and the original live family.

FRAME: bridge
CONSTRUCTION INPUTS: live bank with credits, paid mask order, packed answers, reader 32
VERIFICATION INPUTS: immutable outside digest, exact words and perturbed interruption points
CARRIER: catalytic_tape
REPRO: python -B run_loan.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer redundant paid information and reuse it during search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: structured history, fixed noise limit and supplied residual coding language
"""
from math import comb,isqrt
from evidence import check
from fit_loan import infer
from pair_language import bit,machines


def pack_bits(answers):
    return bytearray(sum(z<<i for i,z in enumerate(answers)).to_bytes((len(answers)+7)//8,'little'))


def put(tape,value):
    tape[:] = value.to_bytes(len(tape),'little')


def encode(diff,e,allowed):
    check(diff.bit_count()==e and not diff&~allowed,'Inconsistent loan')
    if not e:
        return 0
    if e==1:
        return (allowed&(diff-1)).bit_count()
    first = (diff&-diff).bit_length()-1
    second = diff.bit_length()-1
    return comb(second,2)+first


def decode(index,e,allowed):
    if not e:
        check(index==0,'Unexpected discrepancy')
        return 0
    if e==1:
        for _ in range(index):
            allowed &= allowed-1
        check(allowed,'Missing location')
        return allowed&-allowed
    second = (1+isqrt(1+8*index))//2
    return (1<<second)|(1<<(index-comb(second,2)))


def refine(code,left,difference,other):
    # With a single anchor error, the inferred intersection tells us
    # whether it must be inside or outside this disagreement set.
    yes = infer(code,difference.bit_count(),1,other)
    return left&difference if yes else left&~difference


def layout(reader,m,qs,joint,work):
    length = len(qs)
    if length<m.n:
        return None
    limit = 1<<(length-m.n)
    e = next(i for i,x in enumerate(m.start) if x)
    anchor = (m.start[e]&-m.start[e]).bit_length()-1
    amount = comb(length,e)
    if amount>limit and (not joint or e!=1):
        return None
    laws = machines(reader)
    def word(j):
        s = m.names[j//4]
        work[0] += length
        return sum(bit(laws[j%4],s,q)<<i for i,q in enumerate(qs))
    a = word(anchor)
    allowed = (1<<length)-1
    if amount<=limit:
        return a,e,allowed
    for other,bits in enumerate(m.start):
        while bits:
            j = (bits&-bits).bit_length()-1
            bits &= bits-1
            if j==anchor:
                continue
            work[1] += 1
            allowed = refine(reader[32],allowed,a^word(j),other)
            check(allowed,'No compatible error')
            if allowed.bit_count()<=limit:
                return a,e,allowed
    return None


class Loan:
    # The persistent payload during inspection is tape. No retained
    # prediction, residual list, start hash or copy of the original word.
    # Common control flags, counters, m, reader and mask order are separate.
    def __init__(self,reader,m,qs,tape,mode):
        self.reader,self.m,self.qs,self.tape = reader,m,qs,tape
        self.mode = mode
        self.width = len(qs)-m.n
        self.work = [0,0,0,0]
        self.active = False
        self.available = False
        if mode=='clean':
            self.clean = 0

    def plan(self):
        return layout(self.reader,self.m,self.qs,self.mode=='joint',self.work)

    def start(self):
        if self.mode in ('clean','none'):
            self.available = self.mode=='clean'
            return
        check(self.mode in ('joint','anchor'),'Unsupported code')
        info = self.plan()
        if info is None:
            return
        a,e,allowed = info
        value = encode(a^int.from_bytes(self.tape,'little'),e,allowed)
        check(value.bit_length()<=self.width,'No room')
        put(self.tape,value)
        self.active = self.available = True

    def save(self,q):
        if self.available:
            check(0<q<self.m.full,'Illegal question')
            self.work[2] += 1
            if self.mode=='clean':
                self.clean = q
            else:
                put(self.tape,(q<<self.width)|(int.from_bytes(self.tape,'little')%(1<<self.width)))

    def load(self):
        if not self.available:
            return 0
        self.work[3] += 1
        return (self.clean if self.mode=='clean' else
                int.from_bytes(self.tape,'little')>>self.width)

    def restore(self):
        if self.active:
            a,e,allowed = self.plan()
            index = int.from_bytes(self.tape,'little')%(1<<self.width)
            put(self.tape,a^decode(index,e,allowed))
            self.active = False
