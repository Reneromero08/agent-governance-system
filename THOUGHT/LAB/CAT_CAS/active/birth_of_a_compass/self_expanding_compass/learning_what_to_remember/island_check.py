"""Paired mechanism checks of the committed Gen-3 graph search in the Compass lane.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B island_check.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, distinguish crossing an observation boundary from restoring a borrowed register
BRANCH_STATUS: OPEN
OFF_MOONSHOT: historical synthetic graph controls and a self-reported register meter
"""
import ast
import random
import sys
from evidence import ROOT,check,source,digest,ident,seal

CORE = ROOT.parents[2]/'c_wall_1_stconn'/'moonshot_core'
NEON = ROOT.parents[1]/'neon_compass_aids'/'blind_bridge_suite_v5'
SOLVER = CORE/'candidates'/'cand_stconn_eigen_buddy_gen3_distilled.py'
GEN = NEON/'eigen_buddy_wall1_gen2_flux_and_birthday.py'
PANEL = NEON/'eigen_buddy_wall1_gen3_expander_hop.py'
HARN = CORE/'core_wall1_harness.py'
PINS = {
    SOLVER:'c74693f0d056c0ae068b0535d0a04e977adea07fc8ebe0d116e980ef09581400',
    GEN:'d6ee5e596c9ed9f36cabeb31213f2aaea33e44664bd8e552e25650923681e853',
    PANEL:'8f8b29379f84c6f41179184e78f50eb07a9c1e883d751ff84ac47f139b0e37bb',
    HARN:'9d57f54eafaf86a45f58d0652b8dc0b03868886d2651830bf5e743ecde005de0',
}


def external():
    check(all(digest(p.read_bytes())==pin for p,pin in PINS.items()),'Pinned owner changed')
    sys.path.insert(1,str(CORE))
    import core_wall1_harness as h
    check(h.__file__==str(HARN),'Other harness')
    # Load just the graph factory. Do not run training, write owner
    # outputs or invoke an agent worktree or another checkout.
    fn, = [x for x in ast.parse(GEN.read_text()).body if isinstance(x,ast.FunctionDef)
           and x.name=='gen_exact_4reg_chain']
    code = 'from __future__ import annotations\n'+ast.unparse(fn)
    env = dict(random=random,_pack_graph=h._pack_graph,oracle_bfs_reachable=h.oracle_bfs_reachable)
    exec(compile(code,str(GEN),'exec'),env)
    return h,env['gen_exact_4reg_chain']


def variant(arm):
    # The foreign source stays immutable. All changes below are in-memory
    # controls, located by line number within a single pinned revision.
    lines = SOLVER.read_text().splitlines()
    if arm=='no_tape':
        for i in (*range(191,198),*range(447,452)):
            lines[i-1] = ''
        check('tape' not in '\n'.join(lines[171:]),'Partial tape ablation')
    if arm=='no_hopper':
        check(lines[256].strip()=='if not found:','Drift')
        lines[256] = '    if False:'
    if arm=='no_advance':
        check('if count_now < k_max:' in lines[401],'Drift')
        lines[401] = lines[401].replace('count_now < k_max','False')
    env = dict(__name__='island_control',__file__=str(SOLVER))
    exec(compile('\n'.join(lines),str(SOLVER),'exec'),env)
    if arm=='flat_score':
        env['_distilled_score_v3'] = lambda feat:0.0
    return env['solve_stconn']


def run(h,solve,graph):
    n,adj,radj,edges,s,t = graph
    meter = h.SpaceMeter()
    counter = h.StepCounter(max_ops=2500000)
    view = h.GraphView(n,adj,radj,edges,counter)
    try:
        got = solve(view,s,t,meter,counter)
    except h.OpBudgetExceeded:
        return [None,counter.ops,meter.peak_total_bits,meter.peak_cat_bits]
    meter.assert_balanced()
    return [got,counter.ops,meter.peak_total_bits,meter.peak_cat_bits]


def permute(h,graph,seed):
    n,adj,_,_,s,t = graph
    labels = list(range(n))
    random.Random(seed+931704).shuffle(labels)
    edges = [(labels[i],labels[j]) for i,access in enumerate(adj) for j in access]
    return (n,*h._pack_graph(n,edges),labels[s],labels[t])


def main(mode):
    h,factory = external()
    variants = {arm:variant(arm) for arm in
                ('original','no_tape','no_hopper','no_advance','flat_score')}
    rows = []
    for blocks,sizes in [(6,(120,240,480,960)),(20,(320,640,960))]:
        for n in sizes:
            sample = []
            for rep in range(5):
                seed = 9300+10*n+rep
                for positive in (True,False):
                    g = factory(n,positive,seed,n_blocks=blocks)
                    shuffled = permute(h,g,seed)
                    check(h.oracle_bfs_reachable(shuffled[1],*shuffled[-2:])==positive,'Wrong shuffle')
                    results = {k:run(h,f,g) for k,f in variants.items()}
                    results['permuted'] = run(h,variants['original'],shuffled)
                    a,b = results['original'],results['no_tape']
                    check(a[0] is not None and a[:2]==b[:2] and a[2]==b[2]+32 and
                          (a[3],b[3])==(32,0),'Tape ablation changed search')
                    sample.append(dict(n=n,blocks=blocks,seed=seed,positive=positive,results=results))
            print(blocks,n,{k:[sum(p['results'][k][0] is True for p in sample if p['positive']),
                         sum(p['results'][k][0] is False for p in sample if not p['positive']),
                         sum(p['results'][k][0] is None for p in sample)] for k in results},flush=True)
            rows.extend(sample)
    seal('island_check.holo',mode,dict(rows=rows,owners={p.name:v for p,v in PINS.items()},
         revision='2ff013a45',inputs=source('island_check.py')))


if __name__=='__main__':
    check(not sys.flags.optimize,'Assertions required')
    main(sys.argv[1])
