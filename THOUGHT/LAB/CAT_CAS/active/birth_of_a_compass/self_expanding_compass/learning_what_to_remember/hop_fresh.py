"""Fixed Gen-5 candidate. One run per arm on each new 800-island chain.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B hop_bits.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, isolate which bits of a reversible state affect a new observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: four fixed synthetic families of directed graphs and a declared register meter
"""
import sys
from hashlib import sha256
from evidence import check,source,seal,digest,take
from hop_bits import FIVE,OWNERS,external,factories,initial
from island_check import run

OLD = '5be7bcf5a194c31043a8620b8af6299b8af4fe6a62cd963fb7aabf76c9d5f28e'
ALTERNATE = 0x243F6A88


def main(mode):
    check(all(digest(p.read_bytes())==pin for p,pin in OWNERS.items()),'Changed source')
    prior = take('hop_bits.holo',OLD)['rows']
    used = {r['seed'] for r in prior}
    h,_ = external()
    chain,_ = factories(h)
    env = dict(__name__='hop_fresh',__file__=str(FIVE))
    exec(compile(FIVE.read_text(),str(FIVE),'exec'),env)
    base = env['solve_stconn']
    def other(graph,s,t,meter,counter):
        return base(graph,s,t,meter,counter,tape_init=ALTERNATE)
    rows = []
    for i in range(24):
        seed = int.from_bytes(sha256(('compass-hop-800-v1-'+str(i)).encode()).digest()[:8],'big')
        check(seed not in used,'Seed reuse')
        used.add(seed)
        for pos in (True,False):
            g = chain(800,10,pos,seed)
            check(h.oracle_bfs_reachable(g[1],*g[-2:]) is pos,'Unexpected fixture')
            a,b = run(h,base,g),run(h,other,g)
            rows.append(dict(index=i,seed=seed,pos=pos,base=a,alt=b))
            print(i,pos,a[:2],b[:2],flush=True)
    totals = {}
    for arm in ('base','alt'):
        totals[arm] = [sum(r[arm][0] is r['pos'] for r in rows if r['pos']==want)
                       for want in (True,False)]
        totals[arm] += [sum(r[arm][0] is None for r in rows),sum(r[arm][1] for r in rows)]
    wins = [sum(r[x][0] is True and r[y][0] is not True for r in rows if r['pos'])
            for x,y in (('base','alt'),('alt','base'))]
    print('fresh',totals,'only',wins,flush=True)
    seal('hop_fresh.holo',mode,dict(rows=rows,totals=totals,only=wins,initial=[initial(8000),ALTERNATE],
         old=OLD,owners={p.name:v for p,v in OWNERS.items()},
         inputs=source('hop_fresh.py','HOP_FRESH.md','island_check.py','hop_bits.py')))


if __name__=='__main__':
    check(not sys.flags.optimize,'Assertions required')
    main(sys.argv[1])
