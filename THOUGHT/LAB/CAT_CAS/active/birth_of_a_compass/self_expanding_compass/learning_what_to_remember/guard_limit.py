"""A separating example and an indistinguishability result for the new access.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_guards.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to validate a conditional deduction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: deterministic panels with paid sensor comparisons
"""
from itertools import product
from sys import argv
from evidence import check,seal,source
from meter import World
from sensor_switch import apparatus
from guard_verify import evaluator


def compare(second,flip):
    fixtures = list(product((0,1),repeat=3))
    x,u,v = map(list,zip(*fixtures,strict=True))
    detail = [2*a+b for a,b in zip(x,u,strict=True)]
    spare = [2*a+b for a,b in zip(x,v,strict=True)] if second else x
    right = [detail,spare][::(-1 if flip else 1)]+[[0]*len(x)]
    left = [x,x,[0]*len(x)]
    world = World(left,x,right)
    authorized = list(product(range(3),repeat=2))+list(product(range(3,9),repeat=2))
    ask,loan = apparatus(world,len(authorized),381811)
    _,verify = evaluator(world)
    observations = [ask(i,j) for i,j in authorized]
    check(observations==[verify(i,j) for i,j in authorized],'Transcript mismatch')
    future = World(left,u,right)
    score = [int(future.audit(2,j)) for j in (0,1)]
    return dict(loan=loan(),world=world.digest,first=observations[:9],all=observations,
                one=observations[authorized.index((3,6))],change=score)


def main(mode):
    tests = []
    for second in (False,True):
        a,b = (compare(second,flip) for flip in (False,True))
        check(a['first']==b['first'] and a['change']==[1,0] and b['change']==[0,1],
              'Not a hidden conflict')
        check((a['all']==b['all'])==second and (a['one']==b['one'])==second and
              (a['loan']==b['loan'])==second,'Unexpected equivalence')
        tests.append([a,b])
    seal('guard_limit.holo',mode,dict(tests=tests,source=source('guard_limit.py')))


if __name__=='__main__':
    main(argv[1])
