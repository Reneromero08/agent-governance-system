"""Install a learned inverse of all four parent programs.

FRAME: bridge
CONSTRUCTION INPUTS: inherited forward tables, Boolean coordinate tests and reachable states
VERIFICATION INPUTS: literal columns, two-bit schedules, cold interpretation and retention
CARRIER: catalytic_tape
REPRO: python -B run_inverse.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate possible worlds by inverting learned sensor invariants
BRANCH_STATUS: OPEN
OFF_MOONSHOT: equivariant binary probes, fixed sensor, two inversions
"""
from sys import argv
from evidence import check,source,ident,seal,take
from generation_cold import latest,MODEL
from horizon_writer import install,recover,programs
from inverse_language import diagnose


def main(mode):
    net,reader = latest()
    program,study = diagnose(reader)
    after,journal,report = install(net,reader,program)
    inputs = source('INVERSE_PLAN.md','inverse_language.py','learn_inverse.py','build_query.py',
                    'sensor_program.py','horizon_writer.py','law_language.py',
                    'generation_cold.py','extend_writer.py','short_write.py')
    event = dict(origin=MODEL,study=study,program=program,write=report,inputs=inputs)
    packet = dict(origin=MODEL,stage=28,weights=after.export(),state=report['state'],
                  journal=journal,trial=ident(event))
    pin = seal('reader28.holo',mode,packet)
    check(programs(recover(take('reader28.holo',pin)['weights']),28)==reader+[program],'Lost model')
    seal('discover28.holo',mode,dict(reader=pin,event=event))


if __name__=='__main__':
    main(argv[1])
