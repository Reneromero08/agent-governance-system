"""Compare 0 and 40 torus steps with matched restart and local-search limits.

FRAME: readout
OFF-FRAME: independently score the assignments of a peer solver on public examples
CARRIER: catalytic_tape
REPRO: python -B native_pair.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, isolate which step in a supplied repair actually contributes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite planted formula controls on a pinned solver, no general complexity inference
"""
from collections import Counter
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile

from archive import HERE, check, digest, save

PEER = HERE.parents[2]/'c_wall_4_weak_eth'
C = PEER/'kikuchi_torus_avx2.c'
SOURCE = '736023907fa41f885c45e1938da067181894c7f5ef83f473ee090c2e4a2a7a16'
GEN = 'db9efc8ecf98ab4affff08c3633207de7cfc6f9f393346fb43d9edc2ac471afa'
check(digest(C.read_bytes())==SOURCE and
      digest((PEER/'race_avx2_vs_kissat.py').read_bytes())==GEN,'Changed peer')
from CAT_CAS.active.c_wall_4_weak_eth.race_avx2_vs_kissat import gen_barthel_3sat,write_dimacs


def measure(binary,path,seed,steps):
    cmd = [binary,path,'--mode','coupled','--seed',str(seed),'--max-cycles','4',
           '--max-flips','5000','--torus-steps',str(steps)]
    d = json.loads(subprocess.check_output(cmd))
    check(d['mode']=='coupled' and d['seed']==seed and d['n']==500 and d['m']==2907 and
          d['catalytic_sha256_restored'] and set(d['witness'])<={'0','1'} and
          len(d['witness'])==500,'Bad solver response')
    # Check the DIMACS artifact directly, independently of the planting.
    lines = path.read_text().splitlines()
    check(lines[0]=='p cnf 500 2907' and len(lines)==2908,'Bad dimensions')
    bits = d['witness']
    failed = 0
    for line in lines[1:]:
        a,b,c,end = map(int,line.split())
        check(end==0 and all(1<=abs(l)<=500 for l in (a,b,c)),'Malformed clause')
        failed += not any((bits[abs(t)-1]=='1')==(t>0) for t in (a,b,c))
    check(failed==d['final_unsat'],'Wrong clause count')
    return ({k:d[k] for k in ('cycles_used','lanczos_iters','winning_ritz_rank','raw_k2_unsat',
                              'after_torus_unsat','final_unsat','witness','tape_sha16')},
            d['total_ms'])


def main(mode):
    root = Path(os.environ['TMPDIR']).resolve()
    check(root.name=='payload' and 'Scratch' in root.parts and root.is_dir(),'Use managed Scratch')
    work = Path(tempfile.mkdtemp(prefix='paired-solver-',dir=root))
    binary = work/'coupled'
    subprocess.run(['gcc','-pipe','-O3','-march=native','-std=c99','-Wall','-Wextra','-Werror',
                    C,'-lm','-o',binary],check=True)
    groups = {'starts':[(9840,10000+i) for i in range(24)],
              'additional':[(641201+i,1337) for i in range(8)]}
    record = {}
    for name,trials in groups.items():
        rows,times = [],{0:[],40:[]}
        counts = Counter()
        for i,(seed,start) in enumerate(trials):
            clauses,_ = gen_barthel_3sat(500,2907,.240,seed)
            path = work/(str(seed)+'.cnf')
            if not path.exists():
                write_dimacs(str(path),500,clauses)
            row = dict(seed=seed,start=start,input=digest(path.read_bytes()))
            for steps in ([0,40] if i%2==0 else [40,0]):
                arm,elapsed = measure(binary,path,start,steps)
                row[str(steps)] = arm
                times[steps].append(elapsed)
            counts[''.join('Y' if row[a]['final_unsat']==0 else 'N' for a in ('0','40'))] += 1
            rows.append(row)
        record[name] = dict(rows=rows,pairs=dict(counts))
        print(name,dict(counts),'ms',[(j,statistics.median(t)) for j,t in times.items()],flush=True)
    data = dict(arms=[0,40],source=SOURCE,generator=GEN,results=record,
                reader=digest(Path(__file__).read_bytes()))
    save('native_pair.json',mode,data)


if __name__=='__main__':
    main(*sys.argv[1:])
