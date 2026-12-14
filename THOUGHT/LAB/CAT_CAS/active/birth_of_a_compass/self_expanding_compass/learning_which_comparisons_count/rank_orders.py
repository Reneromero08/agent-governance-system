"""Generate left and right fragment streams with constant additional state.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn what makes a partial search informative and use that model to change the search order
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite search orders in a binary measurement language
"""
from itertools import combinations,islice
from math import comb,gcd
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
PREV = ROOT.parent/"reusing_a_full_index"
sys.path.insert(0,str(PREV))
from cursors import check


def lex(m,k,pos):
    # The reflected complement of a colexicographic rank has lex order.
    remainder = comb(m,k)-1-pos
    bound = m
    out = []
    for p in range(k,0,-1):
        lo,hi = p-1,bound
        while lo+1<hi:
            h = (lo+hi)//2
            if comb(h,p)<=remainder:
                lo = h
            else:
                hi = h
        remainder -= comb(lo,p)
        out.append(m-1-lo)
        bound = lo
    return tuple(out)


def shuffled(pos,n,seed):
    # Cycle-walk a balanced bijection until it re-enters [0,n).
    width = ((n-1).bit_length()+1)//2
    mask = (1<<width)-1
    while True:
        x,y = pos>>width,pos&mask
        for k in range(6):
            z = ((y+seed+0x9e3779b9*k)*0x85ebca6b)&0xffffffff
            z = ((z^(z>>16))*0xc2b2ae35)&0xffffffff
            x,y = y,x^((z^(z>>15))&mask)
        pos = (x<<width)|y
        if pos<n:
            return pos


def order(m,k,code,length,seed=0):
    n = comb(m,k)
    check(0<=length<=n and 0<=code<=8,"Bad stream")
    if code==0:
        yield from islice(combinations(range(m),k),length)
        return
    if code==2:
        for z in islice(combinations(range(m-1,-1,-1),k),length):
            yield z[::-1]
        return
    if code in (1,3):
        for j in range(length):
            z = lex(m,k,n-1-j)
            yield z if code==1 else tuple(m-1-i for i in reversed(z))
        return
    if code==8:
        for j in range(length):
            yield lex(m,k,shuffled(j,n,seed))
        return
    step = (n*618034//1000000,n*414214//1000000,m,m*m)[code-4]
    while gcd(n,step)!=1:
        step += 1
    for j in range(length):
        yield lex(m,k,(step*j)%n)


def validate():
    total = 0
    for m in range(5,18):
        for k in (2,3):
            reference = list(combinations(range(m),k))
            n = len(reference)
            check([lex(m,k,i) for i in range(n)]==reference,"Incorrect rank inversion")
            for code in range(9):
                a = list(order(m,k,code,n,m))
                check(sorted(a)==reference and (code!=1 or a==reference[::-1]),"Not a permutation")
                total += len(a)
    return total
