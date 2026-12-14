"""Write the inferred decision program into the expanded EIGEN_BUDDY response bank.

FRAME: bridge
CONSTRUCTION INPUTS: frozen parent, pinned support generator and virtual simulations
VERIFICATION INPUTS: fresh trials, path bounds, lock checks and rollback
CARRIER: catalytic_tape
REPRO: python -B run_union.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, combine independent generators by searching for counterexamples
BRANCH_STATUS: OPEN
OFF_MOONSHOT: three supplied proposal procedures and a bounded two-error game
"""
from sys import argv
from evidence import check,source,ident,seal,take
from authority_cold import NET,current
from horizon_writer import install,recover,programs
from fit_union import learn
from combine_queries import external,WAVE


def main(mode):
    net,reader = current()
    _,wave = external()
    program,study = learn(reader,wave)
    after,journal,report = install(net,reader,program)
    inputs = source('UNION_PLAN.md','combine_queries.py','fit_union.py','learn_union.py',
                    'preimage_search.py','fit_preimage.py','change_generator.py',
                    'authority_cold.py','build_query.py','horizon_writer.py',
                    'extend_writer.py','short_write.py')
    event = dict(origin=NET,study=study,program=program,write=report,inputs=inputs,owner=WAVE)
    packet = dict(origin=NET,stage=31,weights=after.export(),state=report['state'],
                  journal=journal,trial=ident(event))
    pin = seal('reader31.holo',mode,packet)
    check(programs(recover(take('reader31.holo',pin)['weights']),31)==reader+[program],'Lost model')
    seal('discover31.holo',mode,dict(reader=pin,event=event))


if __name__=='__main__':
    main(argv[1])
