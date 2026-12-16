"""Inspect programs and independently run the signed settings on private buttons.

FRAME: bridge
CONSTRUCTION INPUTS: two unlabeled calibration streams, command operations and candidate-independent games
VERIFICATION INPUTS: private products, fresh button wirings, anonymous replies and legal alternatives
CARRIER: catalytic_tape
REPRO: python -B run76.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer competing programs and generate distinguishing interventions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite words, simulated calibration and a reversible weight register
"""
from itertools import product
from random import Random
from collections import Counter
from world76 import symmetric,signed,circle,value


def obstruction(laws,width):
    # A linear functional that vanishes on every reachable pair on
    # this finite clock, yet is nonzero on the desired pair (1,1).
    for n in range(2,12):
        for a,b in product(range(n),repeat=2):
            if (a+b)%n and all((a*laws[0].count(i)+b*laws[1].count(i))%n==0
                               for i in range(width)):
                return [n,a,b]
    return None


def classification(v,code):
    a,b,c = v
    return code[0 if a==b==c else 1 if a==b else 2 if a==c else 3 if b==c else 4]


def inst(width,moves,signals,env):
    table,inv = env
    u = [0]*width
    for i,j in moves:
        s = signals[abs(j)-1]
        u[i] = table[u[i]][s if j>0 else inv[s]]
    return u


def section(width,laws,prog):
    # Consume a completed design. Does one physical setting replay
    # the same prediction in either world, for ANY group?
    def check(moves):
        words = [[] for _ in range(width)]
        for i,j in moves:
            words[i].append(j)
        reduced = []
        for law in laws:
            stack = []
            for i in law:
                for j in words[i]:
                    if stack and stack[-1]==-j:
                        stack.pop()
                    else:
                        stack.append(j)
            reduced.append(stack)
        if reduced[0]==reduced[1] and reduced[0] in ([1],[2]):
            j = reduced[0][0]
            route = [w.count(j)-w.count(-j) for w in words]
            return [j,route]
        return None
    hooks = [check(m) for m in prog["moves"]]
    # If only mixed expressions cancel, specializing the other signal
    # to the identity must still implement the inferred right inverse.
    for h in hooks:
        if h:
            assert all(sum(h[1][i] for i in law)==1 for law in laws)
    return hooks


def exercise(side,original,plan,physical,env):
    m,_ = env
    predictions = [value(w,original,m) for w in plan["laws"]]
    return [value(physical[side],original,m)]+[
        value(physical[side],inst(len(original),moves,predictions,env),m)
        for moves in plan["program"]["moves"]]


def trials(key):
    rng = Random(key+571)
    for name,env,n in [("signed",signed(),12),("clock",circle(11),4),("actions",symmetric(4),6)]:
        m,_ = env
        for _ in range(n):
            yield name,env,[0,rng.randrange(len(m)),rng.randrange(len(m))]
    # Same noncommutative group, accessible subgroup deliberately cyclic.
    m,_ = signed()
    for _ in range(2):
        a = rng.randrange(len(m))
        yield "restricted",signed(),[0,a,m[a][a]]


def play(case,plan,program):
    _,width,laws,key = case
    assert sorted(map(tuple,plan["menu"]))==list(product(range(3),repeat=width))
    rng = Random(key+950)
    by = {}
    example = None
    for name,env,buttons in trials(key):
        table,_ = env
        s = by.setdefault(name,Counter())
        s.update(panels=1)
        first = fixed = None
        # Execute the learner's adaptive stopping rule on both hidden
        # worlds. Continue counterfactually after stopping for the audit.
        outcomes = [None,None]
        for rank,choice in enumerate(plan["menu"]):
            x = [buttons[i] for i in choice]
            distinct = value(laws[0],x,table)!=value(laws[1],x,table)
            if distinct:
                if first is None:
                    first = rank
                if choice==[1+i%2 for i in range(width)]:
                    fixed = True
            for side in range(2):
                v = exercise(side,x,dict(laws=plan["laws"],program=program),laws,env)
                # A fresh injective alphabet, shared only within this triple.
                labels = dict(zip(sorted(set(v)),rng.sample(range(50000),len(set(v)))))
                obs = [labels[z] for z in v]
                result = classification(obs,program["decoder"])
                if outcomes[side] is None:
                    s.update(used=3)
                    if result!=2:
                        outcomes[side] = result
                truth = side if distinct else 2
                s.update(triples=1,hits=int(result==truth),unknown=int(result==-1),
                         wrong=int(result not in (-1,truth)))
                if result!=truth and example is None:
                    example = dict(name=name,buttons=buttons,choice=choice,side=side,
                                   readings=obs,truth=truth,result=result)
        for side,r in enumerate(outcomes):
            s.update(exact=int(r==(side if first is not None else None)),
                     false=int(r is not None and r!=-1 and r!=side))
        s.update(detect=int(first is not None),ranked=int(first==0),fixed=int(bool(fixed)),
                 settings=3*(len(plan["menu"]) if first is None else 1+first))
    return dict(by=by,miss=example)


def grade(case,plan):
    kind,width,laws,key = case
    stop = obstruction(laws,width)
    result = dict(kind=kind,obstruction=stop,recovered=bool(plan and plan["laws"]==laws),arms=[])
    if plan is not None:
        for arm in plan["options"]:
            prog = arm["program"]
            item = None
            if prog:
                hooks = section(width,laws,prog)
                assert not (any(hooks) and stop)
                item = dict(hooks=hooks,cost=sum(map(len,prog["moves"])),**play(case,plan,prog))
            result["arms"].append(item)
    return result
