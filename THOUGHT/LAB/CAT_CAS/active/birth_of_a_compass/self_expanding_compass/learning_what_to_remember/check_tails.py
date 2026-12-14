"""Check hypothetical schedules by literal elimination and remeasure the original panels.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_inquiry_again.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn where to probe from unresolved error corrections
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite set queries and a fixed learned two-state discrepancy rule
"""
from random import Random
from sys import argv,path
from evidence import check,digest,ident,source,take,seal
from inquiry_cold import latest,WEIGHTS
from forecast_tail import PRIOR
from score_sensors import FOREIGN,PIN
from bundle_machine import wiring,terminal
from sensor_program import indices,mask
from unlabeled_meter import bit

PLANS = '4529fe0588327f3b5685632756c363b534314c5258150775490540b66e30a935'


def survivors(n,log):
    out = []
    for s in range(1,1<<n):
        for d in range(2):
            misses = sum(bit(s,q,d)!=z for q,z in log)
            if misses<=2:
                out.append((s,d,2-misses))
    return out


def check_tree(tree,n,seen,available,k):
    outcomes = {s for s,_,_ in seen}
    target = any(s.bit_count()<=2 for s in outcomes)
    if type(tree)==int:
        check(tree==(next(iter(outcomes)) if len(outcomes)==1 else 0),'Leaf error')
        check(not seen or tree or not k,'Premature stop')
        return [int(not target or bool(tree))]*(k+1)
    q,l,r = tree
    check(q in available and k and len(outcomes)>1,'Invalid follow-up')
    def child(z):
        nxt = [(s,d,t-int(z!=bit(s,q,d))) for s,d,t in seen if t or z==bit(s,q,d)]
        return check_tree((l,r)[z],n,nxt,available-{q},k-1)
    return [int(not target)]+[a*b for a,b in zip(child(0),child(1),strict=True)]


def panels(owner,reader,observed,plans):
    wire = wiring(reader[:14])
    out = []
    for row in observed:
        if row['arm']!='learned':
            continue
        n = row['n']
        logs = [log for log,_,_ in row['history']]
        worlds = [survivors(n,log) for log in logs]
        for plan in plans:
            if plan['n']!=n:
                continue
            for (tree,coverage,relevant),log,seen in zip(plan['trees'],logs,worlds,strict=True):
                legal = set(range(1,(1<<n)-1))-{q for q,_ in log}
                check(relevant==any(s.bit_count()<=2 for s,_,_ in seen)
                      and check_tree(tree,n,seen,legal,4)==coverage,'Wrong future')
            summaries = [[0]*9 for _ in range(3)]
            records = []
            for seed,faults,i in row['traces']:
                old = logs[i]
                tree = plan['trees'][i][0]
                j = seed-4921035-300*n
                k = (1,2,2,3,1,2,2,4)[j%8]
                d = j//8
                active = sorted(Random(seed).sample(range(n),k))
                family = ('xor_syndrome','mod_weighted_poly','nonlinear_threshold')[j%3]
                rig = owner.IndependentSwitchBank(n,active,family,seed,
                         mode=('independent_causal','twin_coupled')[d])
                send,finish = terminal(rig,wire,len(old)+4,seed)
                history = []
                def ask(q):
                    z = send(set(indices(q)),reader[14][:2])^int(len(history) in faults)
                    history.append([q,z])
                    return z
                for q,z in old:
                    check(ask(q)==z,'Unreproducible history')
                while isinstance(tree,list):
                    tree = tree[1+ask(tree[0])]
                bill = finish()
                truth = mask(rig.true_intervene())
                added = len(history)-len(old)
                check(truth==mask(active) and tree in (0,truth) and 1<=added<=4 and
                      bill['tape']['issued']==len(history) and
                      all(bit(truth,q,d)^int(t in faults)==z for t,(q,z) in enumerate(history)),
                      'Incorrect claim, billing or sensor mismatch')
                stats = [1,len(old),added,bill['cells'],int(tree==0)]
                stats += [int(tree==truth and added<=h) for h in range(1,5)]
                for t,v in enumerate(stats):
                    summaries[len(faults)][t] += v
                records.append((i,seed,faults,history[len(old):],tree,ident(bill)))
            print(n,plan['arm'],summaries,flush=True)
            out.append(dict(n=n,arm=plan['arm'],rows=summaries,records=records))
    return out


def main(mode):
    _,reader = latest()
    book = take('tails.holo',PLANS)
    check(book['reader']==WEIGHTS and book['observations']==PRIOR and
          source(*book['inputs'])==book['inputs'],'Different forecasts')
    f = FOREIGN/'compass_reader16_cold_handoff.py'
    check(digest(f.read_bytes())==PIN,'Panel code drift')
    path.insert(0,str(FOREIGN))
    import compass_reader16_cold_handoff as owner
    check(str(f)==owner.__file__,'Wrong equipment')
    replay = panels(owner,reader,take('score23.holo',PRIOR)['panels'],book['plans'])
    seal('tail_score.holo',mode,dict(plans=PLANS,panels=PIN,results=replay,
         inputs=source('check_tails.py','forecast_tail.py','sensor_program.py',
                       'unlabeled_meter.py','bundle_machine.py','meter.py')))


if __name__=='__main__':
    main(argv[1])
