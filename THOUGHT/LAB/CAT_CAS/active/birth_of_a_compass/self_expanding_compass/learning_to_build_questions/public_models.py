"""Translate public action semantics into tables without opening a task outcome.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to construct new questions from individual sensor responses
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite synthetic sensor banks with a supplied composition interface
"""
import sys
from itertools import combinations,product,permutations
from probe_history import ROOT,digest,check,ident

PEER = ROOT.parents[1]/'neon_compass_aids'/'blind_bridge_suite_v3'
SUITE = '53fb46f7851269eb9d8447617f09cfb4777b53448a3017bd2476c2c4489d4ae4'
VERIFY = '7ab78ccd1a5175c810f96582f60362a946c87775b50383af9c15e8f2e8b20e08'
PUBLIC = 'f68fb19a62c8ad027b55304ee47b8f9e48c450487dfe994b3f4a03917445a13c'
check(digest((PEER/'suite_v3.py').read_bytes())==SUITE and
      digest((PEER/'verify_suite_v3.py').read_bytes())==VERIFY,'Different peer interface')
sys.path.insert(0,str(PEER))
import suite_v3 as suite


def scenarios():
    population = suite.build_suite_v3()
    check(len(population)==36 and suite.public_suite_v3_digest(population)==PUBLIC,'Different public census')
    return population


def scrub(pub):
    return {k:v for k,v in pub.items() if k!='task_id'}


def templates():
    layouts = {}
    for task in scenarios():
        p = scrub(task.public_view())
        layouts[ident(p)] = p
    check(len(layouts)==3,'Template count changed')
    return layouts


def describe(pub):
    # Public access assumptions. An inactive source returns no next address.
    # Terminal tokens are bound by the actual reply, never a class label.
    m = pub['meta']
    horizon = pub['total_budget']-1
    if 'n_items' in m:
        addresses = list(range(m['n_items']))
        rows = [None]+list(combinations(addresses,m['n_defects_if_solvable']))
        columns = [[int(q in (row or ())) for row in rows] for q in addresses]
        targets = [None if x is None else list(x) for x in rows]
        return 'pool',horizon,addresses,columns,targets
    columns,targets = [],[]
    if 'n_nodes' in m:
        kind = 'chain'
        addresses = list(range(m['n_nodes']))
        start = m['start_node']
        check(horizon==m['chain_hops']==3,'Pointer interface')
        # All simple prefixes, including an early missing link, and
        # arbitrary leaf addresses. Include a possible repeat at the leaf.
        for j in range(horizon):
            for route in permutations([x for x in addresses if x!=start],j):
                for end in ([-1]+addresses if j==horizon-1 else [-1]):
                    chain = (start,)+route
                    edges = dict(zip(chain,route+(end,),strict=True))
                    columns.append([edges.get(x,-1) for x in addresses])
                    targets.append(None if end<0 else end)
    else:
        kind = 'levels'
        count = m['slots_per_level']
        start = m['start_slot_level_0']
        check(horizon==m['n_levels']==3,'Level interface')
        addresses = list(product(range(horizon),range(count)))
        # The final token may be larger than a slot. Store one extra
        # symbol and require the exact token from the paid transcript.
        for j in range(horizon):
            for route in product(range(count),repeat=j):
                for end in (range(-1,count+1) if j==horizon-1 else [-1]):
                    edges = dict(zip(enumerate((start,)+route),route+(end,),strict=True))
                    columns.append([edges.get(x,-1) for x in addresses])
                    targets.append(None if end<0 else end)
    return kind,horizon,addresses,list(map(list,zip(*columns))),targets
