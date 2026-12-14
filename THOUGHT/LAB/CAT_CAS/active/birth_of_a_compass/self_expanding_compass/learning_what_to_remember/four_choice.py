"""Route with a cold ranking. No verifier or case outcome available here.

FRAME: bridge
CONSTRUCTION INPUTS: frozen reader, prior stored action records and public challenge inputs
VERIFICATION INPUTS: external grader only after commitment, paid replies after choice
CARRIER: catalytic_tape
REPRO: python -B run_four.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, cold five-bit selection in an independently authored public suite
BRANCH_STATUS: OPEN
OFF_MOONSHOT: public bridge test with one paid follow-up action
"""
from random import Random
from sys import argv
from evidence import ident,take,source,seal,check
from messages import policy
from transfer_banks import signed
from four_link import tasks,PUBLIC,GENERATOR,CHECKER
from certify import twelve,TWELVE

BOOK = 'c1cb651bfab765dbbf70845fdbfa710e2152bfe3d9e4194a89807ba200b1858d'
ARMS = ('cold','restricted','fixed','permuted','literal')


def recover():
    _,reader = twelve()
    record, = take('memory_B4.holo',BOOK)['runs']
    data = record['surveys']['learned']['data']
    plan = policy(data['positive'],384,reader[-3],reader[-2],32)
    check(ident(plan)==ident(record['controllers']['learned']['plan']) and
          len(plan['ranks'])==32,'Changed plan')
    group = signed().group(4)
    Random(record['seed']).shuffle(group)
    return plan,group


def choose(code,menu,ranks):
    # This function consumes only the message, public menu and static ranking.
    return min(range(len(menu)),key=lambda i:ranks[code].index(menu[i]))


def decode_options(probe,seen,menu):
    # Independent public mathematics, for the literal control and certification.
    lib = signed()
    group = lib.group(4)
    inv = list(map(lib.inverse,group))
    rows = list(zip(group,lib.replies(probe,group,inv),strict=True))
    supports = []
    for test in menu:
        result = {}
        for (f,x),y in zip(rows,lib.replies(test,group,inv),strict=True):
            if x==seen:
                result.setdefault(y,set()).add(int(f[0]*f[1]>0))
        check(result,'First reply outside public group')
        supports.append(result)
    return supports


def route(view,plan,probes):
    raw = view['stage2_menu']
    check(all(cost==view['total_budget']==1 for cost in view['menu_costs']),'Wrong price')
    if view['family']=='balanced_coset_memory_routing':
        # No application of the B4 ranking to this separate public task.
        code = view['stage1_reply']['coset']
        check(0<=code<4,'Coset')
        public = view['meta']['menu_unlock_cosets']
        ranks = [sorted(range(len(raw)),key=lambda j:public[raw[j]]!=x) for x in range(4)]
        def match(x):
            j = choose(x,list(range(len(raw))),ranks)
            return j if public[raw[j]]==x else None
        order = [match(code),match(code),0,match((code+1)%4),match(code)]
        kind = 'public_coset'
    else:
        first = tuple(view['stage1_probe'])
        menu = list(map(tuple,raw))
        code = plan['codes'][probes.index(first)]
        names = [probes.index(x) for x in menu]
        idx = choose(code,names,plan['ranks'])
        shifted = choose((code+1)%32,names,plan['ranks'])
        # Only the independent literal arm chooses via the public reply.
        direct = decode_options(first,tuple(view['stage1_reply']),menu)
        exact = next((j for j,g in enumerate(direct) if all(len(t)==1 for t in g.values())),None)
        order = [idx,idx,0,shifted,exact]
        kind = 'B4'
    check(0<=code<32,'Too many bits')
    return dict(public=ident(view),kind=kind,message=code,choices=dict(zip(ARMS,order,strict=True)))


def main(mode):
    plan,probes = recover()
    public = [t.public_view() for t in tasks()]
    orders = [route(x,plan,probes) for x in public]
    seal('four_choice.holo',mode,dict(reader=TWELVE,book=BOOK,plan=ident(plan),
         generator=GENERATOR,checker=CHECKER,public=PUBLIC,orders=orders,source=source(
              'four_choice.py','four_link.py','four_play.py','FOUR_PLAN.md')))


if __name__=='__main__':
    main(argv[1])
