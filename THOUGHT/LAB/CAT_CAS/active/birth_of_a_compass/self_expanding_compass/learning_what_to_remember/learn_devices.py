"""Continue the failed unlabeled experiment with an optional shared-identity measurement.

FRAME: bridge
CONSTRUCTION INPUTS: the observed independent histories, reopened model and ability to ask across resets
VERIFICATION INPUTS: paid matched controls and independent literal development audit
CARRIER: catalytic_tape
REPRO: python -B run_reliability.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer the reliability of observations and change the next probe
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed anonymous devices and finite corruption languages, distinct probes
"""
from sys import argv
from evidence import ident,seal,check,take,source
from closure_cold import twenty_one,READER
from independent_runs import explain
from restart_meter import exposure
from choose_links import experiment,families
from short_write import write,read,reopen

OLD = '2f02e99d98f842d25ad1e1f73ee99f6851eddee7d485536952a82d12f680b8bd'


def baseline(reader):
    record = take('independent_runs.holo',OLD)
    check(record['prior']==ident(reader) and source(*record['inputs'])==record['inputs'],
          'Original calibration changed')
    state = explain(reader,record['readings'])
    check(ident(state)==ident(record['result']),'Changed calibration outcome')
    return tuple(state['survivors'])


def main(mode):
    net,reader = twenty_one()
    start = baseline(reader)
    def ask(i,same,a,b):
        return exposure(i,same,a,b,388422)
    proposal,study = experiment(reader,start,ask,388422,192)
    used = len(study['paid'])
    print('learner',proposal,used,sum(s for s,_ in study['paid']),'unchained',study['untied'],
          'changes',[(j,len(out),len(bottom)) for j,_,out,bottom in study['transitions']],flush=True)
    controls = []
    for method in ('random_linked','random_independent'):
        code,control = experiment(reader,start,ask,388422,used,method)
        controls.append((method,code,len(control['paid']),control['minima'],ident(control)))
    print('controls',[(c[0],c[1],c[2],len(c[3])) for c in controls],flush=True)
    if not proposal:
        seal('unresolved_links.holo',mode,dict(measurements=study,comparison=controls))
        raise ValueError('Unresolved calibration')
    code = list(proposal)
    from model_check import qualify
    checks = qualify(reader+[code])
    print('qualification',checks,flush=True)
    possibilities = families(tuple(reader[20][:2]),proposal,study['paid'])
    inputs = source('LINK_PLAN.md','learn_devices.py','choose_links.py','restart_meter.py',
                    'independent_runs.py','model_check.py','error_language.py','meter.py',
                    'unlabeled_meter.py','closure_rules.py','sensor_program.py','short_write.py')
    event = dict(previous=ident(reader),code=code,inputs=inputs,study=study,controls=controls,
                 calibration=OLD,validation=checks,families=possibilities)
    result = write(net,reader,code)
    packet = dict(origin=READER,stage=22,trial=ident(event),weights=net.export(),
                  state=result['installed'])
    pin = seal('reader22.holo',mode,packet)
    check(read(reopen(take('reader22.holo',pin)['weights']))==reader+[code],'Cold read')
    seal('discover22.holo',mode,dict(origin=READER,stage=22,pin=pin,event=event,write=result))


if __name__=='__main__':
    main(argv[1])
