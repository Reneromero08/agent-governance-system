"""Change preparation only after checking the inherited menu end to end.

FRAME: bridge
CONSTRUCTION INPUTS: public response columns, inherited instructions, anonymous calibration probes
VERIFICATION INPUTS: physical wires, actual paths and independent response classes after fitting
CARRIER: catalytic_tape
REPRO: python -B run_relay.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, compose reversible preparations at a certified observation limit
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite simulated relays with a supplied source coupling
"""
from sys import argv

from archive import emit,ident,load,source,check
from cold import reader,READERS,DEV
from slots_new import install,instructions,reopen
from register import Search,lost
from relay_meter import Relay,PINS
from relay_search import induce,learn,explore,plan,menu
from relay_verify import verify_word,walk


def train(mode):
    net,prior = reader()
    residual, = load('development.holo',DEV)['main']['open']
    t,d = residual['t'],residual['d']
    old = Search(t,d,prior[:7])
    result,work = old.run(prior[7:])
    check(lost(result)==residual['groups'] and list(map(list,old.broken(result)))==residual['cuts'],
          'Lost earlier diagnosis')
    full = plan(t,d,prior)
    check(full['status']=='infeasible','Revisit planning before changing the meter')
    sizes = [sum(col) for col in menu(t)[0]]
    check(len(t[0])==1<<d and (1<<(d-1)) not in sizes,'No root obstruction')
    longer = plan(t,d+1,prior)
    box = Relay(1,164)
    before = walk(t,d+1,longer,box)
    (pattern,op),trial = induce(box.names,box.probe,t,d,prior)
    after = plan(t,d,prior,op)
    report = verify_word(box,trial['word'],op)
    run = walk(t,d,after,box,trial['word'],op)
    print('diagnosis',lost(result),'before',before,'after',run,flush=True)
    tune = Relay(3,165)
    program,choices = learn(pattern,op,tune.names,tune.probe)
    check(instructions(net,8)==prior,'Stale parent')
    validation = []
    for k,seed in ((2,7711),(4,7712)):
        unseen = Relay(k,seed)
        word,schedule = explore(unseen.names,unseen.probe,program)
        check(word is not None,'Did not transfer')
        independent = verify_word(unseen,word,program[0])
        out = walk(t,d,after,unseen,word,program[0])
        check(out['peak']<before['peak'] and out['bill']<before['bill'],'No validation improvement')
        validation.append(dict(k=k,seed=seed,word=word,search=schedule,validation=independent,
                               physical=out,receipt=unseen.audit()))
    event = dict(parent=READERS[8],failure=DEV,groups=lost(result),work=work,old=full,sizes=sizes,
                 fifth=longer,baseline=before,discovery=trial,replay=run,checked=report,
                 calibration=box.audit(),tuning=tune.audit(),choices=choices,
                 validation=validation,program=program)
    print('validated',program,'tune',event['tuning']['work'],flush=True)
    write = install(net,9,program)
    check(write['rollback']==write['ancestor'],'Bad rollback')
    pin = emit('reader9.holo',mode,dict(stage=9,origin=READERS[8],trial=ident(event),
                                      weights=net.export(),state=write['installed']))
    restored = reopen(load('reader9.holo',pin)['weights'])
    check(instructions(restored,9)==prior+[program],'Damaged handoff')
    emit('calibration.holo',mode,dict(event=event,write=write,pin=pin,instrument=PINS,
              source=source('relay_meter.py','relay_fit.py','relay_verify.py','relay_search.py',
                            'archive.py','cold.py','register.py')))


if __name__=='__main__':
    train(argv[1])
