"""Exhaustive schedules on small sizes and direct measurements on held-out raw switch banks.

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
from evidence import check,ident,digest,seal,source
from inquiry_cold import latest,WEIGHTS,STUDY
from future_questions import Model
from policy_trial import ARMS,EXACT,Trial,exhaustive
from score_sensors import FOREIGN,PIN
from bundle_machine import wiring,terminal
from sensor_program import indices,mask
from unlabeled_meter import bit


def panels(owner,reader,model,arm):
    trial = Trial(reader,model,arm)
    n,cap = model.n,model.cap
    wire = wiring(reader[:14])
    families = ('xor_syndrome','mod_weighted_poly','nonlinear_threshold')
    rows = [[0]*6 for _ in range(3)]
    failed,peer = [],[]
    for j in range(16):
        k = (1,2,2,3,1,2,2,4)[j%8]
        d = j//8
        seed = 4921035+300*n+j
        active = sorted(Random(seed).sample(range(n),k))
        mode = ('independent_causal','twin_coupled')[d]
        bank = owner.IndependentSwitchBank(n,active,families[j%3],seed,mode=mode)
        for f in [()]+[(t,) for t in range(cap)]+[(0,1)]:
            send,finish = terminal(bank,wire,cap,seed)
            raw = []
            def ask(q):
                z = send(set(indices(q)),reader[14][:2])
                raw.append(z)
                return z^int(len(raw)-1 in f)
            claim,log,index = trial.play(ask)
            bill = finish()
            truth = mask(bank.true_intervene())
            check(mask(active)==truth and len(log)==bill['tape']['issued']<=cap and
                  raw==[bit(truth,q,d) for q,_ in log],'Raw law mismatch')
            trial.account((seed,f),claim,log,index,bill)
            if len(f)<2:
                check(claim in (None,truth),'Unsafe answer under contract')
                if k<=2 and claim!=truth:
                    failed.append(j)
            stats = (1,claim==truth,claim is not None and claim!=truth,claim is None,
                     len(log),bill['cells'])
            rows[len(f)] = [a+b for a,b in zip(rows[len(f)],stats,strict=True)]
            peer.append((seed,f,index))
    print(n,arm,12-len(set(failed)),[r[:3] for r in rows],flush=True)
    return dict(n=n,arm=arm,targets=12,guaranteed=12-len(set(failed)),lost=sorted(set(failed)),
                rows=rows,audit=trial.report(),traces=peer if arm=='learned' else [],
                history=trial.leaves if arm=='learned' else [])


def main(mode):
    net,reader = latest()
    src = FOREIGN/'compass_reader16_cold_handoff.py'
    check(digest(src.read_bytes())==PIN,'Changed external source')
    path.insert(0,str(FOREIGN))
    import compass_reader16_cold_handoff as owner
    check(str(src)==owner.__file__,'Incorrect generator')
    exact,raw = [],[]
    for n in (5,7,8):
        model = Model(reader,n,n+5)
        for arm in ARMS+(('exact',) if n==5 else ()):
            exact.append(exhaustive(reader,model,arm))
    for n in (9,10,11):
        model = Model(reader,n,n+5)
        for arm in ARMS:
            raw.append(panels(owner,reader,model,arm))
    seal('score23.holo',mode,dict(model=WEIGHTS,study=STUDY,exact=EXACT,equipment=PIN,
         exhaustive=exact,panels=raw,inputs=source('score_inquiry_again.py','policy_trial.py',
         'future_questions.py','score_reliability.py','sensor_control.py','score_sensors.py',
         'model_check.py','sensor_program.py','error_language.py','unlabeled_meter.py',
         'meter.py','bundle_machine.py','inquiry_cold.py')))


if __name__=='__main__':
    main(argv[1])
