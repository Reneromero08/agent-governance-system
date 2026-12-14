"""Independent historical replay of Neon's support generator with an exact outer guard.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B wave16_replay.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, compare independently constructed generators on shared worlds
BRANCH_STATUS: OPEN
OFF_MOONSHOT: equivariant binary probes, fixed sensor, two inversions
"""
from sys import argv,flags
from evidence import check,take,digest,ident,seal,source
from generation_trial import external,panels,PRIOR,FOREIGN
from inverse_cold import current,NET
from horizon_devices import device
from bundle_machine import wiring
from capacity_trial import panels as previous
from horizon_audit import review
from law_devices import load,device as four_device
from law_trial import cases
from generation_controls import follow,remaining,acquire
from build_query import Bank

WAVE = '36109ed83700ed9fab201f08292c4b62b98b8c6cf4429a5fcde12808f943ffe3'
NEW = 'a0106ccb5d3f80cf5472291f9d8646886d0b452ff68b0fe5aaec5d1f2d3b51e2'
MIXED = '3021120c4f815dc2f3229faf9814fada7d3ee7b7966257da001cac9255dbfb98'


def play(generator,owner,seen,used,ask):
    # In the four-law stress test, this unmodified two-law proposal
    # heuristic treats every nonzero law as overlap. Do not trust such
    # predictions for belief updates or for declaring a result.
    for k in range(4,0,-1):
        if len({s for s,d,r in seen})==1:
            break
        q = generator.generate(seen,used,k)
        check(q not in used and 0<q<generator.full,'Bad proposal')
        seen = remaining(owner,seen,[(q,ask(q))])
        used = used|{q}
    labels = {s for s,d,r in seen}
    return next(iter(labels)) if len(labels)==1 else 0


def two(reader,factory,owner,wave,archive,prior):
    wire = wiring(reader[:14])
    out = []
    for n in range(8,13):
        for bank,seed,d,pattern,flips in (previous if prior else panels)(factory,n):
            row = archive[seed]
            prefix = row['prefix']
            seen = [tuple(x) for x in row['family' if prior else 'seen']]
            used = set(dict(prefix))
            a = wave.CapacitySynthGenerator(n)
            ask,bill = device(reader,wire,bank,seed,d,flips)
            check(all(ask(q)==z for q,z in prefix),'Changed prefix')
            claim = play(a,owner,seen,used,ask)
            truth,log,stamp,cells = bill()
            check(claim in (0,truth),'False claim')
            tail = log[len(prefix):]
            tree = wave.CapacitySynthGenerator(n).build_tree(seen,used,4)
            follow(tree,tail,claim)
            left = ((1<<((1<<n)-1))-2)^sum(1<<q for q in used)
            guarantee = int(any(s.bit_count()<=2 for s,b,c in seen))*review(tree,seen,left,4)[0]
            ref = archive[seed]['trials'][2]['results'][3] if prior else row['scores']['learned']
            stats = [guarantee,int(bool(claim)),len(tail),a.candidates_evaluated,
                     a.coord_ascent_improvements,ref[0],ref[1]]
            out.append([seed,stats,claim,tail,stamp,ident(tree)])
    return out


def four(reader,owner,wave,archive):
    out = []
    for n in range(7,11):
        for seed,d,s,qs,flips in cases(owner,n):
            row = archive[seed]
            seen = [tuple(x) for x in row['seen']]
            a = wave.CapacitySynthGenerator(n)
            scores,receipts = [],[]
            for arm in ('wave','learned'):
                ask,bill = four_device(owner,n,s,d,flips,seed,len(qs)+4)
                check([[q,ask(q)] for q in qs]==row['prefix'],'Different raw prefix')
                tail = []
                def send(q):
                    tail.append((q,ask(q)))
                    return tail[-1][1]
                if arm=='wave':
                    claim = play(a,owner,seen,set(qs),send)
                    count = a.candidates_evaluated
                else:
                    m = Bank(reader,n,seen)
                    claim,work,_ = acquire(m,reader[27],set(qs),4,send)
                    count = work[1]
                receipt = bill()
                labels = {x for x,b,c in remaining(owner,seen,tail)}
                check(s in labels and claim==(s if len(labels)==1 else 0)
                      and receipt['pre']==receipt['post'],'Bad claim or tape')
                scores.extend([int(claim==s),int(d>=2 and claim==s),len(tail),count])
                receipts.append([claim,tail,ident(receipt)])
            out.append([seed,scores,receipts])
    return out


def main(mode):
    _,reader = current()
    factory,_ = external()
    owner = load()
    src = FOREIGN/'compass_invariant_to_generator.py'
    check(digest(src.read_bytes())==WAVE,'Changed generator')
    import compass_invariant_to_generator as wave
    check(str(src)==wave.__file__,'Module collision')
    old = {r['seed']:r for r in take('score25.holo',PRIOR)['records']}
    fresh = {r['seed']:r for r in take('score27.holo',NEW)['rows'] if r['k']==4}
    mixture = {r['seed']:r for r in take('score26.holo',MIXED)['records']}
    result = {}
    for label,call in [('score25',lambda:two(reader,factory,owner,wave,old,True)),
                       ('score27',lambda:two(reader,factory,owner,wave,fresh,False)),
                       ('score26',lambda:four(reader,owner,wave,mixture))]:
        records = call()
        counts = list(map(sum,zip(*(r[1] for r in records),strict=True)))
        print(label,len(records),counts,flush=True)
        result[label] = dict(counts=counts,rows=records)
    seal('wave16.holo',mode,dict(reader=NET,source=WAVE,panels=[PRIOR,NEW,MIXED],
         results=result,inputs=source('wave16_replay.py','generation_trial.py','capacity_trial.py',
         'horizon_devices.py','horizon_audit.py','generation_controls.py','law_trial.py','law_devices.py')))


if __name__=='__main__':
    check(not flags.optimize,'Assertions required')
    main(argv[1])
