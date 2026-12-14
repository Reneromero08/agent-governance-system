"""Use reachable product states to count and select the preimages of reply relations.

FRAME: bridge
CONSTRUCTION INPUTS: forward sensor machines, live worlds, public prior questions and Boolean relation
VERIFICATION INPUTS: literal reply columns, marginal counts and actual reference devices
CARRIER: catalytic_tape
REPRO: python -B run_preimage.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, invert learned sensor machines to construct separating questions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite fold machines, supplied ranking operators and two inversions
"""
from functools import lru_cache
from itertools import product
from evidence import check
from inverse_language import predict,transition
from law_language import decode,emit
from sensor_program import predicted


def machines(reader):
    return tuple(reader[20][:2]+decode(reader[26]))


def bit(law,s,q):
    return predicted(law,s,q) if isinstance(law,int) else emit(law,s,q)


def cells(n,s,t):
    full = (1<<n)-1
    return (full&~(s|t),s&~t,t&~s,s&t)


def advance(law,x,active,z):
    return transition(law,x,z) if active else x


def symbol(law):
    return range(4 if isinstance(law,int) else len(law[0])//2)


def accepted(laws,state,op):
    a,b = state
    if (isinstance(laws[0],int) and not a) or (isinstance(laws[1],int) and not b):
        return 0
    return (op>>(predict(laws[0],a)+2*predict(laws[1],b)))&1


@lru_cache(maxsize=256)
def suffix(laws,shape,op):
    # All questions use this path order. Equal occupancy of the four
    # cells gives the same continuation counts regardless of name labels.
    states = tuple(product(*(symbol(law) for law in laws)))
    end = {s:accepted(laws,s,op) for s in states}
    stack = []
    for j in reversed(range(4)):
        if not shape[j]:
            continue
        links = {s:tuple((advance(laws[0],s[0],j&1,z),advance(laws[1],s[1],j&2,z))
                         for z in (0,1)) for s in states}
        for _ in range(shape[j]):
            stack.append((links,end))
            end = {s:end[l]+end[r] for s,(l,r) in links.items()}
    return end[0,0],stack[::-1]


class Fiber:
    def __init__(self,bank,n,first,second,op,used):
        s,d,_ = first
        t,e,_ = second
        self.laws = bank[d],bank[e]
        self.op = op
        groups = cells(n,s,t)
        shape = tuple(x.bit_count() for x in groups)
        self.count,self.stack = suffix(self.laws,shape,op)
        self.order = []
        for group in groups:
            while group:
                b = group&-group
                self.order.append(b)
                group ^= b
        self.used = set(used)|{0,(1<<n)-1}
        self.excluded = sorted(q for q in self.used if
            op>>(bit(bank[d],s,q)+2*bit(bank[e],t,q))&1)
        self.size = self.count-len(self.excluded)
        check(self.size>=0,'Impossible count')

    def select(self,index):
        check(0<=index<self.size,'Index outside fiber')
        banned = self.excluded
        q,state = 0,(0,0)
        for b,(links,following) in zip(self.order,self.stack,strict=True):
            zero,one = links[state]
            low = [x for x in banned if not x&b]
            left = following[zero]-len(low)
            if index<left:
                state = zero
                banned = low
            else:
                state = one
                index -= left
                q |= b
                banned = [x for x in banned if x&b]
        check(not banned and not index and q not in self.used
              and accepted(self.laws,state,self.op),'Rank/select failure')
        return q
