"""Compile a control obstruction into a sensor interaction.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B check_wall.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, build a new instrument from a preserved relation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible register model with explicit feedback assumptions
"""
from collections import deque
from joint import A, I, inverse

MOTORS = 'aAbB'
GATED = 'uUvV'


def reverse(word):
    return word[::-1].swapcase()


def relation(b):
    """First incomplete orbit. A missing tuple forbids full control."""
    total = 1
    for k in range(1,9):
        total *= 9-k
        origin = I[:k]
        todo = [origin]
        seen = {origin}
        for t in todo:
            for g in A,b:
                nxt = tuple(g[i] for i in t)
                if nxt not in seen:
                    seen.add(nxt)
                    todo.append(nxt)
        if len(seen)<total:
            return seen
    raise ValueError('No obstruction')


def broken(rel,e):
    i,j = e
    def swap(v):
        return j if v==i else i if v==j else v
    return next((t for t in sorted(rel) if tuple(map(swap,t)) not in rel),None)


def guarded(phase):
    # The half-turn preserves this predicate. Conditional inverse cancels
    # the unknown borrowed bit outside the selected two positions.
    key = str(phase)
    return key+'uuuu'+key+'UUUU'


def orbit(seed,program,b):
    """Reposition the new instrument using only blind changes of frame."""
    queue = deque([seed])
    words = {seed:program}
    moves = (A,inverse(A),b,inverse(b))
    while queue:
        edge = queue.popleft()
        for letter,g in zip(MOTORS,moves):
            dest = tuple(sorted(g[x] for x in edge))
            if dest not in words:
                words[dest] = reverse(letter)+words[edge]+letter
                queue.append(dest)
    return words


def connect(words,i,j):
    queue = deque([(i,[])])
    seen = {i}
    while queue:
        x,path = queue.popleft()
        if x==j:
            return ''.join(path+path[:-1][::-1])
        for (a,b),word in words.items():
            if x in (a,b) and a+b-x not in seen:
                seen.add(a+b-x)
                queue.append((a+b-x,path+[word]))
    return None


def lift(g,child=''):
    # g is conditional. The child is a bit-restoring transposition.
    u = reverse(g)+child+'1'+child+g
    k = (u+'0')*2
    return (k+'1')*2


def shift(n):
    n %= 8
    return 'u'*n if n<=4 else 'U'*(8-n)


def direct(b):
    # Send 1 to 0, but avoid sending its opposite to 4.
    for x in I:
        if b[x^4] != (b[x]^4):
            return lift(shift(x-1)+'v'+shift(-b[x]))
    return None


def expand(b):
    rel = relation(b)
    # A violating local edge becomes a generator. If all such edges
    # preserve the relation, reuse one inside a block to reshape a gate.
    cuts = [(i,i+4) for i in range(4)]
    seed = next((edge for edge in cuts if broken(rel,edge)),cuts[0])
    words = orbit(seed,guarded(seed[0]),b)
    macro = connect(words,0,1)
    proof = dict(order=len(next(iter(rel))),size=len(rel),edge=seed,
                 witness=broken(rel,seed),edges=len(words))
    if macro is not None:
        return macro,proof
    # Move the unwanted end of {1,5} out of the way, keeping 1 fixed.
    for k in I:
        if k not in (1,5):
            child = connect(words,5,k)
            if child is not None:
                proof.update(child=child,destination=k)
                return lift('U',child),proof
    return None,proof
