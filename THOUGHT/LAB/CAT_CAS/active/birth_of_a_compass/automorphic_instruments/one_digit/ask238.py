"""Compare third-probe questions without accessing the third replies.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh ask238.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose a third prime probe before seeing its reply
BRANCH_STATUS: OPEN
OFF_MOONSHOT: forecast frame and association recovery on Gaussian prime contrasts
OFF-FRAME: tests a supplied instrument and supplied angular readings
"""

from fractions import Fraction as Q
from itertools import combinations
from predict238 import (P,coordinate,components,ticks,choose,shared,mask,decode,
                        forecast)
from expose238 import exposure
from peel227 import need


def joined(values):
    result = []
    for l,h in sorted(set(values)):
        if result and l<=result[-1][1]+1:
            result[-1][1] = max(h,result[-1][1])
        else:
            result.append([l,h])
    return result


def linked(worlds,d,task):
    # Address one of Bob's original y packets, independently of hidden labels.
    groups = [{},{},{}]
    for key,r in worlds:
        target = key[0 if task=="sign" else 1]
        for j,interval in zip(P[key[1]],forecast(r,d),strict=True):
            groups[j].setdefault(target,[]).append(interval)
    def margin(g):
        sets = [joined(v) for v in g.values()]
        return Q(min(max(a-h,c-b) for s,t in combinations(sets,2)
                     for a,b in s for c,h in t),2*d["cap"])
    return tuple(map(margin,groups))


def addressed(worlds,d,j,v):
    def accepts(key,r):
        l,h = forecast(r,d)[P[key[1]].index(j)]
        return l<=v<=h
    return mask(k for k,r in worlds if accepts(k,r))


def history(base,paid,opts,task):
    prefix = [j for j,z in paid]
    menu = [j for j in range(len(opts)) if j not in prefix]
    worlds = list(components(base,paid,opts))
    m = mask(k for k,r in worlds)
    result = dict(m=m,n=len(worlds),prefix=prefix)
    if decode(m,task):
        return result,worlds
    j,scores = choose(worlds,opts,menu,task)
    h,boxes = choose(worlds,opts,menu,task,True)
    need(all(x>=y for x,y in zip(scores,boxes,strict=True)),"Box shrank")
    collision = shared(worlds,task)
    need(not (collision and max(scores)>0),"Shared catalogue guarantee")
    directed = [linked(worlds,opts[t],task) for t in menu]
    r,i = max(((r,i) for r in range(len(menu)) for i in range(3)),
              key=lambda ri:directed[ri[0]][ri[1]])
    result.update(chosen=j,box=h,menu=menu,scores=list(map(str,scores)),
                  boxes=list(map(str,boxes)),shared=collision,
                  address=[menu[r],i,str(directed[r][i])])
    if task=="sign":
        tail = [exposure(worlds,opts[t]) for t in menu]
        for (clean,reply),score in zip(tail,scores,strict=True):
            need((min(reply)==1)==(score>0),"Volume separation mismatch")
        # Strict guarantee first. Otherwise maximize smaller exposed fraction,
        # then larger exposed fraction, normalized margin and earliest index.
        for w,name in enumerate(("clean","reply")):
            z = max(range(len(menu)),key=lambda n:(
                scores[n]>0,*sorted(tail[n][w]),scores[n]))
            result[name] = menu[z]
        result["tails"] = [[str(f) for pair in a for f in pair] for a in tail]
    return result,worlds


def prefix_only(row,readers,opts,prefix,stress,flip):
    a,x,y,cols = row
    need(len(cols)==len(prefix)==2,"Unpaid observations passed to planner")
    def reverse_rows(rows):
        return [[v[i^1] for i in range(len(v))] for v in rows] if flip else rows
    base = coordinate(a,reverse_rows(x),reverse_rows(y),readers,stress)
    paid = [(k,ticks(reverse_rows(r),opts[k],stress)) for k,r in zip(prefix,cols,strict=True)]
    return base,paid


def plan(row,readers,opts,prefix,stress,flip,task):
    base,paid = prefix_only(row,readers,opts,prefix,stress,flip)
    return history(base,paid,opts,task)[0]
