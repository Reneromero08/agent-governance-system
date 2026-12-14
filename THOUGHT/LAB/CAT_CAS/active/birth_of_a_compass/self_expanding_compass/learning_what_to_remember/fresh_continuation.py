"""Stratified sensor replay on fresh panels with all strategies at the same cap.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_inquiry_again.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn where to probe from unresolved error corrections
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite set queries and a fixed learned two-state discrepancy rule
"""
from itertools import product
from random import Random
from sys import argv,path
from evidence import check,seal,source,ident,digest
from inquiry_cold import WEIGHTS,latest
from policy_trial import Trial
from future_questions import Model
from select_continuation import Selector
from score_sensors import FOREIGN,PIN
from check_tails import survivors,check_tree
from bundle_machine import wiring,terminal
from sensor_program import indices,mask
from unlabeled_meter import bit


def cases(owner,n):
    for i,(d,f,t,r) in enumerate(product(range(2),range(3),range(4),range(4))):
        seed = 18106004+n*1000+i
        rng = Random(seed)
        k = (1,2,2,3)[r]
        active = sorted(rng.sample(range(n),k))
        family = ('xor_syndrome','mod_weighted_poly','nonlinear_threshold')[f]
        mode = ('independent_causal','twin_coupled')[d]
        bank = owner.IndependentSwitchBank(n,active,family,seed,mode=mode)
        flips = ([],[rng.randrange(5)],sorted(rng.sample(range(5),2)),
                 sorted(rng.sample(range(n+9),2)))[t]
        yield bank,seed,d,t,flips


def device(reader,wire,bank,seed,d,flips):
    cap = bank.n+9
    send,finish = terminal(bank,wire,cap,seed)
    log = []
    def ask(q):
        z = send(set(indices(q)),reader[14][:2])^int(len(log) in flips)
        log.append((q,z))
        return z
    def bill():
        invoice = finish()
        truth = mask(bank.true_intervene())
        check(invoice['tape']['issued']==len(log)<=cap and
              len(log)==len(dict(log)) and truth==mask(bank.active) and
              all(bit(truth,q,d)^int(j in flips)==z for j,(q,z) in enumerate(log)),
              'Bad raw prefix, fault or receipt')
        return truth,log,ident(invoice)
    return ask,bill


def play(tree,ask):
    while isinstance(tree,list):
        tree = tree[1+ask(tree[0])]
    return tree


def test_size(owner,reader,wire,n):
    m = Model(reader,n,n+5)
    short = Trial(reader,m,'learned')
    planner = Selector(m,reader)
    rows = []
    for bank,seed,d,t,flips in cases(owner,n):
        # Compute the choice before any new reading. All three arms then
        # access the same underlying device from the start.
        ask,finish = device(reader,wire,bank,seed,d,flips)
        _,prefix,_ = short.play(ask)
        choice,plans = planner.propose(prefix)
        result = play(plans[choice][0],ask)
        truth,log,invoice = finish()
        selected = (result,log,invoice)
        seen = survivors(n,prefix)
        eligible = any(s.bit_count()<=2 for s,_,_ in seen)
        arms = []
        for tree,cov,relevant in plans:
            allowed = set(range(1,(1<<n)-1))-{q for q,_ in prefix}
            check(eligible==relevant and check_tree(tree,n,seen,allowed,4)==cov,
                  'Wrong prediction')
            ask,bill = device(reader,wire,bank,seed,d,flips)
            check(all(ask(q)==z for q,z in prefix),'Nonidentical trial')
            claim = play(tree,ask)
            actual,history,receipt = bill()
            check(truth==actual and claim in (0,actual),'Wrong claim')
            arms.append((claim,history,receipt))
        check(selected==arms[choice] and plans[choice][1][-1]==max(p[1][-1] for p in plans),
              'Selector discrepancy')
        arms.append(selected)
        policies = [0,1,choice]
        guarantee = [int(eligible and plans[j][1][-1]) for j in policies]
        claims = [int(a==truth) for a,_,_ in arms]
        extra = [len(h)-len(prefix) for _,h,_ in arms]
        rows.append(dict(n=n,seed=seed,faults=flips,pattern=t,eligible=eligible,
                         prefix=prefix,choice=choice,guaranteed=guarantee,correct=claims,
                         extra=extra,answers=[(a,h[len(prefix):],b) for a,h,b in arms],
                         plans=plans))
    work = [(p.nodes,p.candidates,p.scored) for p in planner.strategies]
    return rows,work


def summary(rows):
    def total(name):
        return list(map(sum,zip(*(r[name] for r in rows),strict=True)))
    return dict(trials=len(rows),eligible=sum(r['eligible'] for r in rows),
                prefix=sum(len(r['prefix']) for r in rows),switches=sum(r['choice'] for r in rows),
                guaranteed=total('guaranteed'),correct=total('correct'),extra=total('extra'),
                paired=[[sum(r['correct'][2]-r['correct'][j]==d for r in rows)
                         for d in (-1,0,1)] for j in (0,1)])


def main(mode):
    _,reader = latest()
    src = FOREIGN/'compass_reader16_cold_handoff.py'
    check(digest(src.read_bytes())==PIN,'Unexpected panel source')
    path.insert(0,str(FOREIGN))
    import compass_reader16_cold_handoff as owner
    check(str(src)==owner.__file__,'Panel drift')
    wire = wiring(reader[:14])
    records,work = [],[]
    for n in range(8,12):
        rows,effort = test_size(owner,reader,wire,n)
        print(n,summary(rows),flush=True)
        records += rows
        work.append(effort)
    total = summary(records)
    patterns = [summary([r for r in records if r['pattern']==t]) for t in range(4)]
    print('combined',total,flush=True)
    seal('selection.holo',mode,dict(records=records,total=total,timing=patterns,work=work,
         reader=WEIGHTS,generator=PIN,inputs=source('PICK_PLAN.md','fresh_continuation.py',
              'select_continuation.py','continue_reading.py','check_tails.py','policy_trial.py',
              'future_questions.py','sensor_program.py','meter.py','bundle_machine.py')))


if __name__=='__main__':
    main(argv[1])
