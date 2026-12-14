"""Public candidate tables and fixed nonadaptive plans for the independent suite.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn an executable rule for the cost of continued inquiry and use it to revise search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite deterministic reply tables and paid tests in an independent synthetic suite
"""
from itertools import combinations,permutations
import sys
from journal import HERE,check,digest,ident

PEER = HERE.parents[1]/'neon_compass_aids'/'blind_bridge_suite_v2'
PINS = dict(suite_v2='636fcbb7b593adf88697e60840d11c4404a9c23e1986f175c41564615de43ae2',
            verify_suite_v2='9871726d29ed6b2bc49fbddfbbf29cbe4b2e78b81fc8cfb87a925d1dc10b6540')
PUBLIC = '6ee732a8ac27ac6952e5deaa50356e4a902c73284f0802eb9fe651860f175760'
for name,sha in PINS.items():
    check(digest((PEER/(name+'.py')).read_bytes())==sha,'Peer changed')
sys.path.insert(0,str(PEER))
import suite_v2 as s
import verify_suite_v2 as v


def population():
    tasks = s.build_suite_v2()
    check(s.public_suite_digest(tasks)==PUBLIC and len(tasks)==36,'Challenge changed')
    return tasks


def scrub(pub):
    return {k:x for k,x in pub.items() if k!='task_id'}


def public_table(pub):
    q = v._candidate_sets(pub)
    table = [[len(a&b) for b in q+[frozenset()]] for a in q]
    check(pub['coupling_cost']==1,'Variable price')
    depth = pub['total_budget']-v._read_cost_needed(pub)
    check(depth==5,'Budget changed')
    return table,depth


def fixed(table,d):
    n = len(table[0])
    facts = []
    for k in range(1,d+1):
        solutions,best = [],0
        for order in combinations(range(len(table)),k):
            count = len(set(zip(*(table[i] for i in order))))
            best = max(count,best)
            if count==n:
                solutions.append(order)
        facts.append([k,best,len(solutions)])
        if solutions:
            break
    check(solutions,'No distinguishing set')

    def price(order):
        active = [list(range(n))]
        bill = 0
        for i in order:
            remainder = []
            for group in active:
                bill += len(group)
                pieces = {}
                for row in group:
                    pieces.setdefault(table[i][row],[]).append(row)
                remainder.extend(b for b in pieces.values() if len(b)>1)
            active = remainder
        check(not active,'Unresolved')
        return bill

    bill,short = min((price(order),order) for qs in solutions for order in permutations(qs))
    return dict(widths=facts,strict=list(solutions[0]),early=list(short),bill=bill)
