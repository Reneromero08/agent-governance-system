"""Write a new decision and packing program only after validation.

FRAME: bridge
CONSTRUCTION INPUTS: prior instructions, anonymized histories and paid binary feedback
VERIFICATION INPUTS: hidden partitions, unavailable labels and fresh menus after policy freeze
CARRIER: catalytic_tape
REPRO: python -B play.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to change which histories can share an action
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous panels with binary calibration feedback
"""
from sys import argv
from evidence import seal,take,source,ident,check,PINS
from decision_cold import TENTH,reopen_decision
from slots_new import install,reopen,instructions
from veto import induce,validate
from messages import train,confirm


def update(net,prior,event,stage,origin,mode):
    name = 'reader'+str(stage)+'.holo'
    check(instructions(net,stage-1)==prior,'Stale reader')
    write = install(net,stage,event['code'])
    pin = seal(name,mode,dict(origin=origin,stage=stage,trial=ident(event),
                            weights=net.export(),state=write['installed']))
    cold = reopen(take(name,pin)['weights'])
    check(instructions(cold,stage)==prior+[event['code']] and
          write['rollback']==write['ancestor'],'Changed inheritance')
    return dict(origin=origin,stage=stage,pin=pin,event=event,write=write)


def fit(mode):
    net,prior = reopen_decision()
    veto = prior[-1]
    rule,fit = induce(veto)
    audit = validate(veto,rule)
    packer,experiment = train(veto,rule)
    code = rule+packer
    test = confirm(veto,code)
    print('eleven',code,fit['metrics'],audit,test,flush=True)
    event = dict(dependencies=PINS,previous=ident(prior),code=code,fit=fit,check=audit,
                 encoder=experiment,confirm=test,sources=source('write_memory.py','veto.py',
                 'evidence.py','messages.py'))
    packet = update(net,prior,event,11,TENTH,mode)
    seal('memory.holo',mode,packet)


if __name__=='__main__':
    fit(argv[1])
