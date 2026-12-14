"""Frozen retry test with projected and ordinary starts on identical graphs.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_support.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use measured dependence to revise the inherited writer and generate smaller searches
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed response banks and finite deterministic observers with certified group tests
"""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import subprocess
import sys
from evidence import check,source,seal
from hop_bits import FIVE,OWNERS,external,factories,initial
from support_walk import walk,candidate,choices,controls

SIZES = (800,1100)


def panel(size,keep):
    h,_ = external()
    chain,_ = factories(h)
    old,new = candidate(None),candidate(keep)
    demo = controls(h,chain(20,16,True,9700),keep)
    rows = []
    for i in range(24):
        seed = int.from_bytes(sha256(('compass-visible-v1-%d-%d'%(size,i)).encode()).digest()[:8],'big')
        proposal = choices(size*10,i,keep)
        for pos in ((True,False) if i<8 else (True,)):
            g = chain(size,10,pos,seed)
            check(all(len(a)==4 for d in g[1:3] for a in d),'Out-of-domain graph')
            start = initial(g[0])
            original = walk(h,old,g,start,None)
            first = walk(h,new,g,start,keep)
            check(original[:3]==first[:3],'Different original trace')
            runs = {}
            if first[0] is not True:
                for word in sorted(set(proposal.values())):
                    runs[str(word)] = walk(h,new,g,word,keep)
            check(h.oracle_bfs_reachable(g[1],*g[-2:])==pos,'Invalid graph')
            rows.append(dict(index=i,seed=seed,positive=pos,first=first,original=original,
                             proposals=proposal,runs=runs))
        if i%4==3:
            print('completed',size,i+1,flush=True,file=sys.stderr)
    return dict(rows=rows,interruptions=demo)


def total(part):
    rows = part['rows']
    counts = {}
    for key in ('initial',*rows[0]['proposals']):
        c = dict(found=0,negative=0,wrong=0,attempts=0,ops=0,caps=0,repeats=0,draws=0,
                 unfinished=0,recovered=0)
        for row in rows:
            path = [row['first']]
            if key!='initial' and row['runs']:
                path.append(row['runs'][str(row['proposals'][key])])
                c['repeats'] += int(path[0][2]==path[1][2])
            c['ops'] += sum(x[1] for x in path)
            c['caps'] += sum(x[0] is None for x in path)
            c['attempts'] += len(path)
            c['draws'] += sum(x[3][1] for x in path)
            c['recovered'] += sum(x[3][3]>0 for x in path)
            out = path[-1][0]
            c['unfinished'] += int(out is None)
            c['found'] += int(out is True and row['positive'])
            c['wrong'] += int(out is True and not row['positive'])
            c['negative'] += int(out is False and not row['positive'])
        counts[key] = c
    return counts


def main(mode):
    from support_transfer import infer
    from support_cold import MODEL,latest
    _,reader = latest()
    account = infer(reader[34])['(4,)']
    mask = account['mask']
    print('learned support',hex(mask),'probes',account['arms']['learned']['calls'],flush=True)
    def play(size):
        result = subprocess.run([sys.executable,'-B','-u',__file__,'panel',str(size),str(mask)],
                                stdout=subprocess.PIPE,check=True,text=True)
        part = json.loads(result.stdout)
        part['counts'] = total(part)
        print('scored',size,part['counts'],flush=True)
        return part
    # Independent size panels. No process shares live graph state or output files.
    with ThreadPoolExecutor(max_workers=len(SIZES)) as pool:
        panel_data = dict(zip(SIZES,pool.map(play,SIZES),strict=True))
    seal('retry34.holo',mode,dict(reader=MODEL,projection=account,panels=panel_data,owner=OWNERS[FIVE],
         inputs=source('SUPPORT_TRANSFER.md','support_graph.py','support_walk.py','support_transfer.py',
                       'support_cold.py','projected_machine.py','support_probe.py','hop_bits.py',
                       'island_check.py')))


if __name__=='__main__':
    check(not sys.flags.optimize,'Assertions required')
    if sys.argv[1]=='panel':
        print(json.dumps(panel(int(sys.argv[2]),int(sys.argv[3]))))
    else:
        main(sys.argv[1])
