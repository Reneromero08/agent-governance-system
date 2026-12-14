"""Which bits alter a graph observation? Paired controls on four Gen-5 families.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B hop_bits.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, isolate which bits of a reversible state affect a new observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: four fixed synthetic families of directed graphs and a declared register meter
"""
import ast
import random
import sys
from hashlib import sha256
from struct import Struct
from evidence import check,digest,seal,source
from island_check import CORE,NEON,PANEL,PINS,external

FIVE = CORE/'candidates'/'cand_stconn_eigen_buddy_gen5_distilled.py'
CHAIN = NEON/'eigen_buddy_wall1_gen4_rolling_hopper.py'
BROOM = NEON/'eigen_buddy_wall1_gen5_firsthit_and_stride.py'
OWNERS = {**PINS,
    FIVE:'2129e3ce69813f5eeddb33c4e4204c9b1295dd93cb4260e7aeed897a3502af92',
    CHAIN:'5e67cfe31cc45905f95eede4719a3776c550b4965198971a6b5fc7427416ac21',
    BROOM:'9e129c51d0f6050747d10a81911f4d7dd65d20245a6e2aae82c7e4aaa07c1c9a'}
MASK = (1<<32)-1
LOW = (1<<18)-1
PACK = Struct('<BII').pack


def factories(h):
    env = dict(random=random,_pack_graph=h._pack_graph,oracle_bfs_reachable=h.oracle_bfs_reachable)
    for path,name in ((PANEL,'_build_4reg_block'),(CHAIN,'gen_exact_4reg_rand_id_chain'),
                      (BROOM,'gen_rand_match_twosided_broom')):
        fn, = [x for x in ast.parse(path.read_text()).body
               if isinstance(x,ast.FunctionDef) and x.name==name]
        exec(compile('from __future__ import annotations\n'+ast.unparse(fn),str(path),'exec'),env)
    return env['gen_exact_4reg_rand_id_chain'],env['gen_rand_match_twosided_broom']


def initial(n):
    return ((n*2654435761)^0x243F6A88)&MASK


class Ordinary:
    # The public initial word is recomputed on demand from graph size.
    def __init__(self,n):
        self.n = n
        self.total_draws = self.total_reversals = 0

    def begin(self,salt):
        self.word = (initial(self.n)+salt)&MASK
        return salt&MASK

    def draw(self):
        self.word = (1664525*self.word+1013904223)&MASK
        self.total_draws += 1
        return self.word

    def end(self,salt,draws):
        pass


def variant(kind):
    # In-memory controls only. The recording variables are grader state.
    lines = FIVE.read_text().splitlines()
    check(lines[250].strip()=='meter.alloc_reg(32, catalytic=True)' and
          lines[777].strip()=='cat_rng.flush_to_tape()' and
          lines[782].strip()=='meter.free_reg(32, catalytic=True)','Candidate changed')
    if kind=='short':
        lines[47] = '_MASK32 = 262143'
        for i in (250,782):
            lines[i] = lines[i].replace('32,','18,')
    elif kind=='ordinary':
        lines[250] = '    meter.alloc_reg(32)'
        for i in (*range(252,260),*range(777,782)):
            lines[i] = ''
        lines[259] = '    cat_rng = Ordinary(n)'
        lines[782] = '    meter.free_reg(32)'
    lines.insert(782,'    record(cat_rng.total_draws,cat_rng.total_reversals)')
    tally = []
    env = dict(__name__='hop_control',__file__=str(FIVE),Ordinary=Ordinary,
               record=lambda a,b:tally.append([a,b]))
    exec(compile('\n'.join(lines),str(FIVE),'exec'),env)
    return env['solve_stconn'],tally


def compare(h,drivers,g,chain):
    n,adj,radj,edges,s,t = g
    if chain:
        check(all(len(row)==4 for d in (adj,radj) for row in d),'Irregular chain')
    class Trace(h.GraphView):
        def out_neighbor(self,u,idx):
            trace.update(PACK(0,u,idx))
            return super().out_neighbor(u,idx)

        def in_neighbor(self,u,idx):
            trace.update(PACK(1,u,idx))
            return super().in_neighbor(u,idx)
    arms = dict(base=None,high=initial(n)^(MASK^LOW),zero=0,a=0x243F6A88,b=0x85A308D3,ordinary=None)
    if chain:
        arms['short'] = None
    out = {}
    for key,word in arms.items():
        solve,tally = drivers.get(key,drivers['base'])
        trace = sha256()
        m,c = h.SpaceMeter(),h.StepCounter(max_ops=2500000)
        v = Trace(n,adj,radj,edges,c)
        check(not tally,'Unconsumed control')
        try:
            ans = solve(v,s,t,m,c,tape_init=word)
        except h.OpBudgetExceeded:
            ans,steps = None,None
        else:
            m.assert_balanced()
            steps = tally.pop()
            check(steps[0]>0 and steps[1]==(0 if key=='ordinary' else steps[0]),'Wrong inverse count')
        out[key] = dict(ans=ans,ops=c.ops,path=trace.hexdigest(),steps=steps,
                        bits=[m.peak_total_bits,m.peak_cat_bits],override=word)
    base = out['base']
    for key in (['ordinary','short','high'] if chain else ['ordinary']):
        r = out[key]
        check(all(r[f]==base[f] for f in ('ans','ops','path')),'Changed observation '+key)
        if base['steps']:
            check(r['steps'][0]==base['steps'][0],'Changed draw count')
    return out


def main(mode):
    check(all(digest(p.read_bytes())==pin for p,pin in OWNERS.items()),'Unexpected owner')
    h,_ = external()
    make,mask = factories(h)
    drivers = {k:variant(k) for k in ('base','ordinary','short')}
    rows = []
    for scale,n in ((36,1536),(64,2048),(500,5000),(800,8000)):
        chain = scale>=500
        panel = []
        for rep in range(5):
            seed = 9300+10*n+rep
            for pos in (True,False):
                g = make(scale,10,pos,seed) if chain else mask(n,pos,seed,depth=scale)
                check(h.oracle_bfs_reachable(g[1],*g[-2:])==pos,'Wrong graph')
                scores = compare(h,drivers,g,chain)
                check(pos or not any(v['ans'] for v in scores.values()),'False positive')
                panel.append(dict(scale=scale,n=n,seed=seed,pos=pos,scores=scores))
            print(scale,rep,'positive',[(k,v['ans']) for k,v in panel[-2]['scores'].items()],flush=True)
        print('summary',scale,{k:[sum(p['scores'][k]['ans'] is True for p in panel),
              sum(p['scores'][k]['ans'] is None for p in panel),
              sum(p['scores'][k]['path']!=p['scores']['base']['path'] for p in panel)]
              for k in scores},flush=True)
        rows.extend(panel)
    seal('hop_bits.holo',mode,dict(rows=rows,owners={p.name:v for p,v in OWNERS.items()},
         inputs=source('HOP_PLAN.md','hop_bits.py','island_check.py'),revision='6c9451812'))


if __name__=='__main__':
    check(not sys.flags.optimize,'Assertions required')
    main(sys.argv[1])
