"""Substitute the borrowed register for the Gen-3 cloud sampler in memory.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_borrow.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, distinguish crossing an observation boundary from restoring a borrowed register
BRANCH_STATUS: OPEN
OFF_MOONSHOT: historical synthetic graph controls and a self-reported register meter and a reversible sampler
"""
from evidence import check,seal,source
from island_check import external,variant,SOLVER,run,PINS
from walk_register import stream,matched,WORDS


def adapter():
    # Hash-locked lines in revision 2ff013a45 only. No edit to the
    # owner candidate. Keep both other walkers and all thresholds.
    lines = SOLVER.read_text().splitlines()
    check('def sample_cloud' in lines[259] and 'return vis' in lines[273],
          'Unexpected cloud implementation')
    for i in (*range(191,198),*range(447,452)):
        lines[i-1] = ''
    lines[262] = '            with sampler.session((start*2654435761+seed_off*1013904223+17)&0xFFFFFFFF) as draw:'
    lines[270] = '                st = draw()'
    for i in range(263,273):
        lines[i] = '    '+lines[i]
    body = '\n'.join(lines)
    env = dict(__name__='borrow_adapter',__file__=str(SOLVER))
    exec(compile(body,str(SOLVER),'exec'),env)
    def attached(sampler,ordinary):
        def solve(g,s,t,meter,counter):
            env['sampler'] = sampler
            meter.alloc_reg(32,catalytic=not ordinary)
            try:
                return env['solve_stconn'](g,s,t,meter,counter)
            finally:
                meter.free_reg(32,catalytic=not ordinary)
        return solve
    return attached


def graph(mode):
    h,factory = external()
    wrap = adapter()
    original = variant('original')
    rows = []
    for blocks,sizes in [(6,(120,240,480,960)),(20,(320,640,960))]:
        for n in sizes:
            for rep in range(5):
                seed = 9300+10*n+rep
                for goal in (True,False):
                    g = factory(n,goal,seed,n_blocks=blocks)
                    base = run(h,original,g)
                    values = []
                    for word,ordinary in ((0,False),(WORDS[1],False),(WORDS[2],False),(WORDS[1],True)):
                        sampler,finish = stream(word,ordinary)
                        result = run(h,wrap(sampler,ordinary),g)
                        record = finish()
                        check(result[0] is not True or goal,'False positive')
                        values.append([result,record])
                    zero,a,b,other = values
                    check(base==zero[0] and a[0][:3]==other[0][:3] and matched(a[1],other[1]),
                          'Sampler fails matched control')
                    rows.append(dict(blocks=blocks,n=n,seed=seed,goal=goal,base=base,arms=values))
        group = [r for r in rows if r['blocks']==blocks]
        print('blocks',blocks,[(sum(r['arms'][j][0][0] is True for r in group),
              sum(r['arms'][j][0][0] is None for r in group),
              sum(r['arms'][j][0][1]!=r['base'][1] for r in group)) for j in range(4)],flush=True)
    seal('borrow_graph.holo',mode,dict(owners={p.name:v for p,v in PINS.items()},
         rows=rows,inputs=source('BORROW_PLAN.md','walk_register.py','borrow_graph.py','island_check.py')))
