"""Certify simultaneous and delayed alternatives under arbitrary query substitution.

FRAME: readout
OFF-FRAME: terminal predictions from anonymous one-step processes
CARRIER: catalytic_tape
REPRO: python3 -B audit_tide.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inventing a paid departure from one-job optimality
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim
"""
from itertools import combinations
from functools import cache
from briar_check import ends,settle


def plant(g,v,w,coupled):
    rules = [(g,v[0]|w[0])]
    for i in range(len(v)-1):
        rules.append((g|w[i],w[i+1]))
        rules.append((g|v[i]|(w[i] if coupled else 0),v[i+1]))
        if coupled:
            rules.append((g|v[i],w[i+1]))
        for x in v[i+1:]:
            rules.append((x|v[i],w[i+1]))
    return rules


def transition(rules,x):
    y = x
    for trigger,target in rules:
        if x&trigger==trigger:
            y |= target
    return y


def verify(u,rules,log,jobs):
    for x,y in log:
        assert y==transition(rules,x)
    for s,z,b,e,_ in jobs:
        assert z==settle(rules,s)
        assert ends(u,log[:e],s)==(z,z)
        # Reconstruct the escape groups from the identical incoming log.
        prefix = log[:b]
        while True:
            l,h = ends(u,prefix,s)
            if l==h:
                break
            prefix.append([l,transition(rules,l)])
        assert len(prefix) in (e,e-1)


def small(d,coupled):
    # Only the set of acquired handles and singleton certificates matter.
    g = 1
    v = [2<<i for i in range(d)]
    w = [x<<d for x in v]
    u = (1<<(2*d+1))-1
    rules = plant(g,v,w,coupled)
    seed = [(a|b,a|b) for a,b in zip(v,w[1:])]
    probes = [(x,transition(rules,x)) for x in range(u+1)]
    def covers(x,y):
        return sum(1<<i for i in range(d-1) if v[i]&x and not w[i+1]&y)
    assert all(covers(x,y).bit_count()<=1 for x,y in probes)
    @cache
    def solve(a,mask):
        if a==u:
            return {(0,mask)}
        possibilities = set()
        x = a
        while True:
            y = probes[x][1]
            if y&~a:
                for k,bits in solve(a|y,mask|covers(x,y)):
                    possibilities.add((k+1,bits))
            if x==0:
                break
            x = (x-1)&a
        return possibilities
    frontier = solve(g,0)
    first = min(k for k,m in frontier)
    after = min(d-1-m.bit_count() for k,m in frontier if k==first)
    joint = min(k+d-1-m.bit_count() for k,m in frontier)
    if d==2:
        brute = next(k for k in range(4) if any(
            ends(u,seed+list(batch),g)==(u,u) and
            ends(u,seed+list(batch),v[0])==(v[0],v[0])
            for batch in combinations(probes,k)))
        assert brute==joint
    return [d,int(coupled),first,after,joint,len(frontier)]


def census():
    return [small(d,c) for d in range(2,6) for c in (False,True)]
