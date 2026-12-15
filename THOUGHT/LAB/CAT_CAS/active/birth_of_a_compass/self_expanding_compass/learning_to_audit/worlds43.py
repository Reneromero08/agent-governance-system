"""Preserve every row across blind orders. Only the grader sees its orientation.

FRAME: bridge
CONSTRUCTION INPUTS: matched paid practice, then only the chosen action's site and fee
VERIFICATION INPUTS: independent rows, unchosen outcomes, exact references and rollback
CARRIER: catalytic_tape
REPRO: python -B run43.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which evidence to discard and when to build a new clock
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows and a charged software search
"""
from random import Random
from collections import Counter
from books43 import b,join,peers,metered,serve,require

SEED = 4337100
BAGS = 48
PREFIX = 640
FUTURE = 128
PRIMARY = ("word","inverted","switch")
STRESS = ("square","jitter","fair","constant")


def orders(seed):
    """Only the grader calls this. A new word, shift and origin in every bag."""
    r = Random(seed+6)
    n = PREFIX+FUTURE
    def tape(inv,length=n):
        d = r.randint(25,53)
        word = [r.randrange(2) for _ in range(d)]
        require(len(set(word))==2,"constant word")
        return [word[t%d]^((t//d)%2 if inv else 0) for t in range(length)]
    yield "word",tape(False)
    yield "inverted",tape(True)
    pos = r.randint(210,330)
    yield "switch",tape(False,pos)+tape(True,n-pos)
    start = r.randrange(2)
    d = r.randint(11,21)
    yield "square",[start^((t//d)%2) for t in range(n)]
    blocks = []
    while len(blocks)<n:
        blocks.extend([start]*(d+r.randint(-3,3)))
        start ^= 1
    yield "jitter",blocks[:n]
    yield "fair",[r.randrange(2) for _ in range(n)]
    yield "constant",[r.randrange(2)]*n


def external(book,policy,params,w30,w31):
    newer = metered(book,w31,14,14,2)
    return dict(join=join(book),lag=serve(book,policy,params)[0]+(params[0]-1)*(len(book)-1),
                neon30=metered(book,w30,14,2)["priced"],neon31=newer["strict_priced"],
                neon31_lag=newer["priced"],
                left=sum(row[2][16] for row in book),right=sum(row[2][17] for row in book))


def paired(rows):
    def test(names):
        return b.interval(rows,names,"learn")
    comparisons = ("reset","simple","raw","frozen","lag","neon31","join")
    return dict({k:test([k]) for k in comparisons},
                best=test([k for k in rows[0] if k!="learn"]))
