"""Single structural test of the restored Folio library.

FRAME: readout
OFF-FRAME: one installed monotone cell on anonymous binary modes
CARRIER: catalytic_tape
REPRO: python3 -B audit_clasp.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, when feedback changes the available language
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
"""
from collections import Counter
from random import Random
from resource import getrusage, RUSAGE_SELF
import sys
from time import process_time

from audit_vantage import ROOT,digest,envelope,open_record,pack,transition
from audit_graft import seal
from clasp import discover,solve
from clasp_check import truth,inventory,oracle,adaptive,independent,validate

PIN = 'c65532ef119175673c6c53d53ddb694d7468f036aea2964e486466732b110d7f'
KIND = 'compass.clasp.v1'


def census():
    base = list(range(1,7))
    for domain in range(1,64):
        rows = [x for x in base if domain>>(x-1)&1]
        for y in range(1<<len(rows)):
            if all(not y>>i&1 or y>>j&1 for i,x in enumerate(rows)
                   for j,z in enumerate(rows) if x&z == x):
                yield 3,rows,[y]


def transfer():
    for n in (8,11,14):
        rng = Random(1003100+n)
        possible = [x for x in range(1<<n) if x.bit_count()==n//2]
        for _ in range(3):
            rows = rng.sample(possible,min(64,len(possible)))
            yield n,rows,[sum(rng.getrandbits(1)<<i for i in range(len(rows))) for _ in range(4)]
    yield 64,[1<<j for j in range(64)],[(1<<64)-1]


def run(mode):
    assert __debug__ and mode in ('record','check')
    record = mode=='record'
    start = process_time()
    cpu,work,sham = Counter(),Counter(),Counter()
    source = (ROOT/'folio.holo').read_bytes()
    program = open_record(source,PIN,'compass.folio.v1')
    tables = truth(program)
    lib = discover(tables,work)
    assert set(lib['sizes']) == set(inventory(tables))
    reads = []
    for x in range(16):
        key = lib['name']+'/'
        while program[key]>=0:
            key += str((x>>program[key])&1)
        reads.append(len(key.split('/')[1]))
    lib['reads'] = reads
    cpu['learn'] = process_time()-start
    start = process_time()
    packet = envelope(KIND,lib,[transition({},lib,'derive',0)],'repair by composition')
    lib = open_record(packet,digest(packet),KIND)
    cpu['holo'] = process_time()-start
    start = process_time()
    # Relabel all operators and reverse the four inputs. Check by function,
    # allowing the tie among equal languages to be broken differently.
    perm = [int(format(x,'04b')[::-1],2) for x in range(16)]
    names = sorted(tables,reverse=True)
    twin = discover({str(i):[tables[k][x] for x in perm] for i,k in enumerate(names)},sham)
    assert {w for w,_ in lib['recipes']} == {w for w,_ in twin['recipes']}
    twin['reads'] = []
    for x in perm:
        key = names[int(twin['name'])]+'/'
        while program[key]>=0:
            key += str((x>>program[key])&1)
        twin['reads'].append(len(key.split('/')[1]))
    ops = list(inventory(tables).values())
    raw,one,allops = [tuple(sorted(v)) for v in oracle(list(range(1,7)),3,ops)]
    _,installed,_ = oracle(list(range(1,7)),3,[lib['table']])
    _,_,reverse = oracle([1,3,7,15],5,ops)
    outside = adaptive(tuple(reverse),15,5)
    assert outside == 2
    cpu['oracle'] += process_time()-start
    print('selected',lib['name'],lib['sizes'],lib['guards'],'control',names[int(twin['name'])],
          'sizes',len(raw),len(one),len(allops),'reverse',outside,flush=True)
    cases,totals,small,depths = [],Counter(),Counter(),Counter()
    for stream in (census(),transfer()):
        for n,rows,goals in stream:
            start = process_time()
            solution = solve(lib,n,rows,goals,work)
            cpu['construct'] += process_time()-start
            start = process_time()
            payment = validate(lib,n,rows,goals,solution)
            totals.update(payment)
            d = len(solution['order'])
            if n==3:
                domain = sum(1<<(x-1) for x in rows)
                y = sum(((goals[0]>>i)&1)<<(x-1) for i,x in enumerate(rows))
                assert d == adaptive(allops,domain,y)
                depths[d] += 1
                for k,words in [('wire',raw),('one',installed),('mixed_one',one),('full',allops)]:
                    small[k] += int(any(domain & (w^y)==0 for w in words))
            else:
                assert d == independent(n,rows,goals)
                print(n,d,solution['order'][:14],dict(payment),flush=True)
            cpu['oracle'] += process_time()-start
            start = process_time()
            control = solve(twin,n,rows,goals,sham)
            assert len(control['order'])==d
            validate(twin,n,rows,goals,control)
            cpu['sham'] += process_time()-start
            cases.append(dict(n=n,rows=rows,goals=goals,solution=solution))
        print('cases',len(cases),'depths',dict(depths),'unconditional',dict(small),flush=True)
    start = process_time()
    payload = dict(lib=lib,pin=digest(packet),cases=cases,totals=totals,work=work,small=small)
    seal('clasp.holo',packet,record)
    seal('clasp_cases.json',pack(payload)+b'\n',record)
    cpu['seal'] += process_time()-start
    print('totals',dict(totals),dict(work),dict(cpu),getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    run(sys.argv[1])
