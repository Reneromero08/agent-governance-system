"""Commit the induced certificate and its preferred search fallback to weights.

FRAME: bridge
CONSTRUCTION INPUTS: reader 24, binary machine and internally generated six-name families
VERIFICATION INPUTS: separate enumeration, proof checks, cold weight recovery and unseen trials
CARRIER: catalytic_tape
REPRO: python -B run_capacity.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recognize when a desired guarantee has become impossible
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary set queries with a supplied two-error envelope
"""
from sys import argv
from evidence import check,seal,ident,source,take
from horizon_cold import NEW,current
from capacity_choice import propose
from horizon_writer import install,recover,programs


def main(mode):
    net,reader = current()
    code,study = propose(reader)
    net,journal,audit = install(net,reader,code)
    event = dict(origin=NEW,study=study,write=audit,inputs=source(
        'CAPACITY_PLAN.md','learn_capacity.py','capacity_grammar.py','capacity_choice.py',
        'horizon_cold.py','fit_horizon.py','horizon_logic.py','horizon_writer.py',
        'continue_reading.py','future_questions.py','extend_writer.py','short_write.py',
        'sensor_program.py','error_language.py'))
    packet = dict(origin=NEW,stage=25,weights=net.export(),state=audit['state'],
                  journal=journal,trial=ident(event))
    pin = seal('reader25.holo',mode,packet)
    check(programs(recover(take('reader25.holo',pin)['weights']),25)==reader+[code],'Bad decode')
    seal('discover25.holo',mode,dict(reader=pin,event=event))


if __name__=='__main__':
    main(argv[1])
