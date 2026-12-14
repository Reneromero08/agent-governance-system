"""Compare Gen-4 to Gen-3 on the exact previous chain cases, changing one mechanism at a time.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B ring_check.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, isolate how retaining and advancing verified islands changes reachability
BRANCH_STATUS: OPEN
OFF_MOONSHOT: paired historical chain tests with declared register accounting
"""
import sys
from evidence import check,source,take,digest,seal
from island_check import CORE,external,run,permute

REV = 'fe49aa39d'
NEW = CORE/'candidates'/'cand_stconn_eigen_buddy_gen4_distilled.py'
PIN = 'cf0b27f7bd2fd5c25adad88b4cb1e0611f242bd7079e4995c5bb3247ba3b3c21'
PAST = '213c1adb1326d2c2fe69f0315d1dde7d89952684ee400bf747aac3fdee638f11'


def variant(arm):
    lines = NEW.read_text().splitlines()
    def replace(i,a,b):
        check(lines[i-1].count(a)==1,'Drift')
        lines[i-1] = lines[i-1].replace(a,b)
    if arm=='no_tape':
        for i in (*range(197,204),*range(578,583)):
            lines[i-1] = ''
        check('tape' not in '\n'.join(lines[179:]),'Partial tape control')
    elif arm=='no_hopper':
        replace(263,'if not found:', 'if False:')
    elif arm=='no_queue':
        replace(541,'q.append(cur)','pass')
    elif arm=='one_pass':
        replace(390,'(0, 1)','(0,)')
    elif arm=='fifo':
        replace(394,'pass_id == 1','False')
    elif arm=='one_signature':
        replace(532,'> k_ring','> 1')
    elif arm=='no_calibration':
        replace(320,'min(walk_w_max, max(5, times[3] * 3))','walk_w_max')
    env = dict(__name__='ring_control',__file__=str(NEW))
    exec(compile('\n'.join(lines),str(NEW),'exec'),env)
    if arm=='flat_score':
        env['_distilled_score_v3'] = lambda features:0.0
    return env['solve_stconn']


def main(mode):
    h,make = external()
    check(digest(NEW.read_bytes())==PIN,'Other solver')
    previous = take('island_check.holo',PAST)['rows']
    variants = {arm:variant(arm) for arm in ('original','no_tape','no_hopper','no_queue',
                'one_pass','fifo','one_signature','no_calibration','flat_score')}
    rows = []
    for p in previous:
        n,seed,blocks,pos = [p[k] for k in ('n','seed','blocks','positive')]
        graph = make(n,pos,seed,n_blocks=blocks)
        shifted = permute(h,graph,seed)
        check(all(h.oracle_bfs_reachable(g[1],*g[-2:])==pos for g in (graph,shifted)),
              'Incorrect expectation')
        scores = {name:run(h,f,graph) for name,f in variants.items()}
        scores['permuted'] = run(h,variants['original'],shifted)
        scores['gen3'] = p['results']['original']
        a,b = scores['original'],scores['no_tape']
        check(a[0] is not None and a[:2]==b[:2] and a[2]==b[2]+32 and
              (a[3],b[3])==(32,0),'Borrow affected the search')
        rows.append(dict(n=n,seed=seed,blocks=blocks,pos=pos,scores=scores))
        if len(rows)%10==0:
            print(blocks,n,{k:sum(r['scores'][k][0] is True for r in rows[-10:] if r['pos'])
                            for k in scores},flush=True)
    stats = {}
    for arm in scores:
        stats[arm] = [sum(r['scores'][arm][0]==r['pos'] for r in rows
                          if r['blocks']==blocks and r['pos']==pos)
                      for pos in (True,False) for blocks in (6,20)]
        stats[arm] += [sum(r['scores'][arm][0] is None for r in rows),
                       sum(r['scores'][arm][1] for r in rows)]
    print(stats,flush=True)
    seal('ring_check.holo',mode,dict(stats=stats,revision=REV,candidate=PIN,
         past=PAST,records=rows,inputs=source('ring_check.py','island_check.py')))


if __name__=='__main__':
    check(not sys.flags.optimize,'Assertions required')
    main(sys.argv[1])
