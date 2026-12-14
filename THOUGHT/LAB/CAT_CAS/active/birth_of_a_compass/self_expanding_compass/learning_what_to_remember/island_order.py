"""Factor the relabeling intervention into vertex names and neighbor index order.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B island_order.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, isolate representation dependence in island search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: paired historical chain tests with declared register accounting
"""
import random
import sys
from evidence import check,source,take,digest,seal,ident
from island_check import external,run,permute
from ring_check import variant,PIN,NEW

RING = 'd22a05a3543acc300affde6a3d25cc4fe1bf4be5d22de322ff7f09f45441f49d'


def present(graph,labels,names,order):
    n,adj,radj,edges,s,t = graph
    mapping = labels if names else list(range(n))
    def translate(rows):
        result = [None]*n
        for u,row in enumerate(rows):
            result[mapping[u]] = tuple(mapping[v] for v in
                                       (sorted(row,key=labels.__getitem__) if order else row))
            check(set(result[mapping[u]])=={mapping[v] for v in row},'Changed edges')
        return tuple(result)
    a,b = translate(adj),translate(radj)
    return n,a,b,tuple(map(frozenset,a)),mapping[s],mapping[t]


def main(mode):
    h,factory = external()
    check(digest(NEW.read_bytes())==PIN,'Changed solver')
    solve = variant('original')
    rows = []
    for p in take('ring_check.holo',RING)['records']:
        if p['blocks']!=20:
            continue
        n,pos,seed = p['n'],p['pos'],p['seed']
        graph = factory(n,pos,seed,n_blocks=20)
        base = run(h,solve,graph)
        check(base==p['scores']['original'],'Baseline drift')
        # Index zero reconstructs the known presentation. The seven new
        # reorderings are paired stress tests of the same underlying graph.
        for j in range(8 if pos else 1):
            key = seed+931704+j*173263
            labels = list(range(n))
            random.Random(key).shuffle(labels)
            scores = dict(original=base)
            for name,on,sort in [('names',True,False),('order',False,True),('both',True,True)]:
                g = present(graph,labels,on,sort)
                check(h.oracle_bfs_reachable(g[1],*g[-2:])==pos,'Changed reachability')
                scores[name] = run(h,solve,g)
                if not j and name=='both':
                    check(g==permute(h,graph,seed) and scores[name]==p['scores']['permuted'],
                          'Paired case mismatch')
            rows.append(dict(n=n,seed=seed,pos=pos,variant=j,permutation=ident(labels),scores=scores))
    check(len(rows)==135,'Missing presentation')
    report = {}
    for key in ('original','names','order','both'):
        report[key] = [sum(r['scores'][key][0]==r['pos'] for r in rows
                           if r['pos']==pos and bool(r['variant'])==new)
                       for pos,new in ((True,False),(True,True),(False,False))]
        report[key].append(sum(r['scores'][key][0] is None for r in rows))
    print('correct old, additional, negative, then timeouts',report,flush=True)
    print('12503',[[a,p[0]] for r in rows if r['seed']==12503 and r['pos'] and not r['variant']
                   for a,p in r['scores'].items()],flush=True)
    seal('island_order.holo',mode,dict(records=rows,total=report,panel=RING,candidate=PIN,
         inputs=source('island_order.py','ring_check.py','island_check.py')))


if __name__=='__main__':
    check(not sys.flags.optimize,'Assertions required')
    main(sys.argv[1])
