"""Match the board comparison on caps, device identity and fault policy.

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
from evidence import check,source,digest,ident,take,seal
from inquiry_cold import latest,WEIGHTS
from score_sensors import FOREIGN,PIN
from forecast_tail import PRIOR
from bundle_machine import wiring,terminal
from unlabeled_meter import bit
from sensor_program import mask,indices
from future_questions import Model,unique
from continue_reading import Follow,start,live,move

OWNER = 'ad9ac91b0b297388d214b9f1b96b0fc0309347c4ae8b9ebda691ee78bb899ced'


def trace(m,policy,neon,wire,reader,rig,seed,d,prefix,errors,schedule,method,idx):
    send,finish = terminal(rig,wire,len(prefix)+6,seed)
    log = []
    def ask(q):
        i = len(log)
        corrupt = i in errors and (schedule=='carry' or i<len(prefix))
        z = send(set(indices(q)),reader[14][:2])^int(corrupt)
        log.append((q,z))
        return z
    check(all(ask(q)==z for q,z in prefix),'Different panel')
    state = start(m,log)
    seq = idx if method=='indexed' else int(ident(log)[:16],16)
    rng = Random(2026121413+seq)
    used = set(dict(log))
    paths = []
    for j in range(7):
        out = unique(live(state))
        alt,rivals = neon.solve_and_sample_rivals(m.n,log,2)
        check(live(state) and out==alt,'Whole posterior disagrees with guard')
        if out or j==6:
            break
        if method=='learned':
            q = policy.ask(state,used,6-j)
        else:
            q = neon.choose_separating_query(m.n,used,rivals,rng)
        check(q and q<m.full and q not in used,'Repeated or improper probe')
        used.add(q)
        z = ask(q)
        paths.append((q,z))
        state = move(m,state,q,z)
    bill = finish()
    truth = mask(rig.true_intervene())
    check(bill['tape']['issued']==len(log) and out in (None,truth) and
          all(z==bit(truth,q,d)^int(i in errors and (i<len(prefix) or schedule=='carry'))
              for i,(q,z) in enumerate(log)),'Bad reply or tape')
    return paths,out,ident(bill)


def main(mode):
    _,reader = latest()
    for stem,pin in [('compass_reader16_cold_handoff',PIN),
                     ('compass_reader23_extra_question_upgrade',OWNER)]:
        check(digest((FOREIGN/(stem+'.py')).read_bytes())==pin,'Owner drift')
    path.insert(0,str(FOREIGN))
    import compass_reader16_cold_handoff as owner
    import compass_reader23_extra_question_upgrade as neon
    check(all(module.__file__==str(FOREIGN/(module.__name__+'.py'))
              for module in (owner,neon)),'Module collision')
    wire = wiring(reader[:14])
    book = take('score23.holo',PRIOR)
    results = {}
    records = []
    delayed = 0
    for panel in book['panels']:
        if panel['arm']!='learned':
            continue
        n = panel['n']
        m = Model(reader,n,n+5)
        policy = Follow(m,reader,'learned')
        rigs = {}
        for seed,errors,index in panel['traces']:
            j = seed-4921035-300*n
            k = (1,2,2,3,1,2,2,4)[j%8]
            d = j//8
            if seed not in rigs:
                active = sorted(Random(seed).sample(range(n),k))
                family = ('xor_syndrome','mod_weighted_poly','nonlinear_threshold')[j%3]
                rigs[seed] = owner.IndependentSwitchBank(n,active,family,seed,
                        mode=('independent_causal','twin_coupled')[d])
            prefix = panel['history'][index][0]
            delayed += any(f>=len(prefix) for f in errors)
            outcomes = []
            for method in ('indexed','learned','prefix'):
                for schedule in ('clean','carry'):
                    data = trace(m,policy,neon,wire,reader,rigs[seed],seed,d,prefix,
                                 errors,schedule,method,len(records))
                    seq,out,bill = data
                    row = results.setdefault(method+'_'+schedule,[0]*9)
                    for h in range(7):
                        row[h] += int(out is not None and len(seq)<=h)
                    row[7] += min(4,len(seq))
                    row[8] += len(seq)
                    outcomes.append(data)
            records.append((seed,errors,index,outcomes))
        print(n,len(records),flush=True)
    print('delayed',delayed,results,flush=True)
    check(len(records)==816 and delayed==189 and
          results['indexed_clean'][:5]==[0,101,258,498,570] and
          results['indexed_clean'][6]==628 and results['learned_carry'][:5]==[0,178,370,547,598]
          and results['learned_carry'][7]==2169,'Original results did not replay')
    seal('matched23.holo',mode,dict(study=PRIOR,owner=OWNER,panel=PIN,reader=WEIGHTS,
         delayed=delayed,results=results,trials=records,
         inputs=source('match_extra.py','sensor_program.py','bundle_machine.py',
                       'meter.py','continue_reading.py','future_questions.py')))


if __name__=='__main__':
    main(argv[1])
