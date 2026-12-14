"""Sealed synthetic and foreign evaluation. No unknown state reaches a controller.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_sensors.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, change how to probe when the sensor model fails
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed noiseless anonymous devices with one binary answer per query
"""
from hashlib import sha256
from itertools import combinations,product
from random import Random
from sys import argv,path
from evidence import ROOT,check,source,digest,ident,seal,pack
from sensor_cold import TWENTY,twenty
from sensor_program import cost,indices,mask
from sensor_control import literal,trial,run
from bundle_machine import wiring,terminal

FOREIGN = ROOT.parents[1]/'neon_compass_aids'/'knowability_bridge'
PIN = 'eae7c323ae72a48e6a0e94e9214330dad4c71251c7627fc3304893dab99e4b89'


def account(table,mode,s,out,only,paid,classes):
    for key in ('all',str(min(s.bit_count(),3))):
        row = table.setdefault(mode,{}).setdefault(key,[0]*8)
        for j,x in enumerate((1,out==s,out is not None and out!=s,out is None,
                              paid,out is not None and out!=only,only==s and out is None)):
            row[j] += x
        row[7] = max(row[7],paid)
    if mode=='old':
        account(table,'guard',s,out if out==only else None,only,paid,classes)
        account(table,'decode',s,only,only,paid,classes)
    if mode=='new':
        classes.append(int(only is None))


def cases(n,kind):
    if kind in ('all','noise'):
        return range(1,1<<n)
    if kind=='pair':
        return [mask(xs) for k in (1,2) for xs in combinations(range(n),k)]
    rng = Random(816002+n)
    return [mask(rng.sample(range(n-1),k-1)+[n-1] if i%2 else rng.sample(range(n),k))
            for k in (1,2,3,9,17) for i in range(12)]


def sweep(reader,n,kind):
    rows,ambiguous = {},[]
    counted = set()
    small = set()
    sample = sha256()
    flip = 0 if kind=='noise' else -1
    modes = ['old','hand','new'] if n<=16 else ['hand','new']
    for s in cases(n,kind):
        for d in (0,1):
            for mode in modes:
                out,only,fam,log,tape = trial(n,reader,mode,s,d,910051+257*s+d,flip)
                account(rows,mode,s,out,only,len(log),ambiguous)
                sample.update(pack([s,d,mode,out,only,list(log.items()),tape['log']]))
                if n<=8:
                    possibilities = literal(n,log)
                    from_clauses = {x for x in range(1,1<<n)
                                    if any((x&t)==x and all(x&c for c in clauses)
                                           for _,t,clauses in fam)}
                    check(possibilities==from_clauses,'Bad reconstruction')
                    check(only==(next(iter(possibilities)) if len(possibilities)==1 else None),
                          'Bad uniqueness')
                if mode=='new' and kind in ('all','pair'):
                    t = tuple(log.values())
                    counted.add(t)
                    if s.bit_count()<=2:
                        small.add(t)
    if small:
        check(len(small)==n*n,'Small supports collided')
        if kind=='all':
            check(len(counted)>len(small),'Larger support needs a refusal')
    print(kind,n,{k:v['all'] for k,v in rows.items()},flush=True)
    return dict(size=n,kind=kind,results=rows,unresolved=sum(ambiguous),
                leaves=len(counted),small=len(small),digest=sample.hexdigest())


def banks(owner):
    families = ('xor_syndrome','mod_weighted_poly','nonlinear_threshold')
    for n in (16,32,64,128,256):
        for j,k in enumerate((1,2,3,4)):
            seed = 888000+20*n+j
            s = sorted(Random(seed).sample(range(n-1),k))
            yield 'non_twin',seed,owner.IndependentSwitchBank(
                n,s,families[j%3],seed,mode='independent_causal')
    for n in (16,32,64,128,256,512):
        for j,k in enumerate((1,2,3,3,3,4,7)):
            seed = 919000+100*n+7*j+1
            s = sorted(Random(seed).sample(range(n),k))
            yield 'twin',seed,owner.IndependentSwitchBank(n,s,families[(n+j)%3],seed)
    for n in (11,19,37,79,165,257):
        for j,k in enumerate((1,2,2,3,5)):
            for t,device in enumerate(('independent_causal','twin_coupled')):
                seed = 872692+100*n+10*j+t
                s = sorted(Random(seed).sample(range(n-1),k-1)+[n-1])
                yield 'new_'+device,seed,owner.IndependentSwitchBank(n,s,families[j%3],seed,mode=device)


def external(reader):
    src = FOREIGN/'compass_reader16_cold_handoff.py'
    check(digest(src.read_bytes())==PIN,'External generator changed')
    path.insert(0,str(FOREIGN))
    import compass_reader16_cold_handoff as owner
    check(str(src)==owner.__file__,'Unexpected generator')
    wire = wiring(reader[:14])
    rows,receipts,ambiguous = {},[],[]
    outside = {}
    for name,seed,fixture in banks(owner):
        n = fixture.n
        table = rows.setdefault(name,{})
        for mode in ('old','hand','new'):
            send,bill = terminal(fixture,wire,cost(n),seed)
            out,only,fam,log = run(n,reader,mode,lambda q:send(set(indices(q)),reader[14][:2]))
            receipt = bill()
            check(receipt['tape']['issued']==len(log),'Read count')
            s = mask(fixture.true_intervene())
            check(s==mask(fixture.active),'Unexpected ground truth')
            if not any(s&t==s and all(s&c for c in clauses) for _,t,clauses in fam):
                outside.setdefault(name,[]).append([seed,mode])
            account(table,mode,s,out,only,len(log),ambiguous)
            receipts.append([name,n,seed,mode,s,out,only,fam,list(log.items()),receipt])
    for key,row in rows.items():
        print('bank',key,{k:v['all'] for k,v in row.items()},flush=True)
    return dict(tables=rows,records=receipts,script=PIN,outside=outside)


def main(mode):
    _,reader = twenty()
    data = [sweep(reader,n,k) for k,sizes in (
        ('all',range(7,13)),('pair',(16,32,64,128)),('scale',(257,1024,8192)),
        ('noise',(8,))) for n in sizes]
    foreign = external(reader)
    seal('sensor_transfer.holo',mode,dict(reader=TWENTY,policy=ident(reader),tests=data,
         external=foreign,inputs=source('score_sensors.py','sensor_control.py','sensor_program.py',
                  'sensor_lab.py','sensor_cold.py','bundle_machine.py','meter.py','run_sensors.py')))


if __name__=='__main__':
    main(argv[1])
