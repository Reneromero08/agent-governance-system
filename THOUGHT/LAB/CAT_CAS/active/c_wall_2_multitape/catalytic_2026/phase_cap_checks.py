"""Finite checks for the 19 December phase discussion.
FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B phase_cap_checks.py
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: Q31 and Q34, local constraints and global cancellation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite peeled readouts only
"""
from itertools import combinations_with_replacement as multisets, combinations, product
from pathlib import Path
import ast
from math import comb, prod, log2
from functools import reduce
from operator import xor


def check(ok):
    if not ok:
        raise ValueError('failed certificate')


def thirteen():
    src = Path(__file__).with_name('ThirteenCap.lean').read_text()
    def array(key):
        block = src.split('def '+key+' :',1)[1].split(':=',1)[1].split('/--',1)[0]
        return ast.literal_eval(block.replace('#','').strip())
    cols, polys = array('A_cols'), array('f_monoms')
    check(list(map(len,polys))==[58,79,93,90,137,147])
    # Boolean subset transform of each coefficient vector.
    tables = []
    for terms in polys:
        tab = bytearray(8192)
        for v in terms:
            tab[v] ^= 1
        for b in range(13):
            for r in range(8192):
                if r>>b&1:
                    tab[r] ^= tab[r^(1<<b)]
        tables.append(tab)
    for x in range(32):
        shifts = [reduce(xor,(v for b,v in enumerate(row) if x>>b&1),0) for row in cols]
        for r in range(8192):
            state, out = r, 0
            for j,s in enumerate(shifts):
                state ^= s
                out ^= tables[j][state]
                state ^= s
            check(state==r and out==(x==31))
    print('ThirteenCap 262144, exact restoration')


def insert(basis,row):
    # RHS in low bit. Return false exactly for 0=1.
    while row>1:
        h = row.bit_length()-1
        if h not in basis:
            basis[h] = row
            return True
        row ^= basis[h]
    return row==0


def mul(x,y):
    # GF(4) in polynomial basis.
    twice = (x<<1)^(7 if x&2 else 0)
    return (x if y&1 else 0)^(twice if y&2 else 0)


def cap(m):
    if m==6:
        pairs = [(0,0),(1,2),(4,8),(5,16),(6,24),(9,22),(17,11)]
        return 5,3,range(7),pairs
    points = [(x,y,mul(x,x)^mul(x,y)^mul(2,mul(y,y))) for x,y in product(range(4),repeat=2)]
    def encode(pt,t):
        return sum(mul(a,t)<<(2*i) for i,a in enumerate(pt))
    return 6,4,[*range(8),15],[(encode(p,1),encode(p,2)) for p in points[:9]]


def solve(m):
    # Each tail argument is a separate block. By multilinearity only basis
    # vectors are needed. Expand ordered choices directly, counting modulo 2.
    width,c,labels,pairs = cap(m)
    k = m-2
    masks = [r for r in range(1<<width) if r.bit_count()<=2]
    types = [v for v in multisets(range(c),k) if m==6 or v.count(3)<=1]
    index = {v:i for i,v in enumerate(types)}
    units = [sum(1<<i for i,u in enumerate(masks) if v&u==u) for v in range(1<<width)]
    basis = {}
    rows = []
    for a in range(k+1):
        for fixed in multisets(range(c),k-a):
            choices = []
            for j,label in enumerate(labels):
                vec = 0
                for extra in product([b for b in range(c) if label>>b&1],repeat=a):
                    t = tuple(sorted(fixed+extra))
                    if t in index:
                        vec ^= 1<<((len(types)*j+index[t])*len(masks))
                choices.append(vec)
            for x in range(4):
                shifts = [(p if x&1 else 0)^(q if x&2 else 0) for p,q in pairs]
                for v in masks:
                    row = int(a==k and x==3)
                    for vec,shift in zip(choices,shifts):
                        row ^= (vec*units[v^shift])<<1
                    rows.append(row)
                    check(insert(basis,row))
    sol = 0
    for h,row in sorted(basis.items()):
        sol |= (((row&(sol|1)).bit_count())&1)<<h
    check(all(((row&(sol|1)).bit_count()%2)==0 for row in rows))
    check(len(basis)=={6:1008,8:5168}[m])
    print('m, bits, equations, unknowns, rank',m,width+k*c,len(rows),len(labels)*len(types)*len(masks),len(basis))


def obstruction():
    # GF(16), X^4+X+1. Check 10 triples by enumeration.
    def twice(x):
        return (x<<1)^(19 if x&8 else 0)
    shifts = [(0,x,x<<4,17*x,twice(x)^(twice(twice(x))<<4)) for x in range(16)]
    for i,j,k in combinations(range(5),3):
        check(len({a[i]^a[k]^b[j]^b[k] for a,b in product(shifts,repeat=2)})==256)
    basis = {}
    for x,offsets in enumerate(shifts):
        for r in range(256):
            row = sum(1<<(1+256*j+(r^s)) for j,s in enumerate(offsets))
            insert(basis,row | int(x==15))
    # Verify contradiction by tracking elimination provenance independently.
    piv = {}
    for i in range(4096):
        x,r = divmod(i,256)
        row = sum(1<<(256*j+(r^s)) for j,s in enumerate(shifts[x]))
        used = 1<<i
        while row:
            h = row.bit_length()
            if h not in piv:
                piv[h] = row,used
                break
            v,w = piv[h]
            row ^= v
            used ^= w
        if not row and (used>>3840).bit_count()%2:
            hits = [0]*1280
            for n in range(4096):
                if used>>n&1:
                    for j,s in enumerate(shifts[n>>8]):
                        hits[256*j+(s^(n&255))] ^= 1
            check(not any(hits) and len(basis)==1100)
            print('10 triples, rank',len(basis),'contradiction rows',used.bit_count())
            return
    raise ValueError('no contradiction')


if __name__=='__main__':
    for m in range(3,13):
        total = 1<<(m*m)
        forbidden = sum(comb(m+1,h)*prod((1<<m)-(1<<j) for j in range(h-1))
                        for h in range(2,m+2))
        check(4*(total-forbidden)>=total)
        print('I5 volume bound',m,round(m*m-log2(total-forbidden),7))
    thirteen()
    obstruction()
    solve(6)
    solve(8)
    for m in (15,16,17,31,32):
        c = m.bit_length()
        actual = 2*c-6*((c+3)//4)
        claimed = 2*(((m+1).bit_length()-1)//4)
        print('m, construction saving, claimed saving',m,actual,claimed)
