"""Learn a branch in the question policy and write the resulting program.

FRAME: bridge
CONSTRUCTION INPUTS: reader 23 and self-generated search failures on six-name prefixes
VERIFICATION INPUTS: cold network reconstruction, full rollback and independent enumeration
CARRIER: catalytic_tape
REPRO: python -B run_horizon.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when to change how the next probe is chosen
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary set queries with a supplied two-error envelope
"""
from sys import argv
from evidence import check,seal,ident,source,take
from inquiry_cold import latest,WEIGHTS
from fit_horizon import propose
from horizon_writer import install,recover,programs


def main(mode):
    net,reader = latest()
    code,study = propose(reader)
    after,journal,audit = install(net,reader,code)
    event = dict(origin=WEIGHTS,study=study,write=audit,inputs=source(
        'HORIZON_PLAN.md','learn_horizon.py','fit_horizon.py','horizon_logic.py',
        'horizon_writer.py','inquiry_cold.py','continue_reading.py','future_questions.py',
        'extend_writer.py','short_write.py','sensor_program.py','error_language.py'))
    packet = dict(origin=WEIGHTS,stage=24,weights=after.export(),state=audit['state'],
                  journal=journal,trial=ident(event))
    pin = seal('reader24.holo',mode,packet)
    check(programs(recover(take('reader24.holo',pin)['weights']),24)==reader+[code],'Bad decode')
    seal('discover24.holo',mode,dict(reader=pin,event=event))


if __name__=='__main__':
    main(argv[1])
