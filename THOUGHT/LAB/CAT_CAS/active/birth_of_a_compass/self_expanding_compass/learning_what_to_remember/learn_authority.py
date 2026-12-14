"""Store permission and a strategy change policy in reader 30.

FRAME: bridge
CONSTRUCTION INPUTS: reader 29 with retained parent, abstract games and hypothetical openings
VERIFICATION INPUTS: exact replay, protected behavior, independent meters and kernel audit
CARRIER: catalytic_tape
REPRO: python -B run_authority.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when changing question generators preserves a guarantee
BRANCH_STATUS: OPEN
OFF_MOONSHOT: supplied arithmetic and strategy language with two inversions
"""
from sys import argv
from evidence import check,source,ident,seal,take
from preimage_cold import latest,MODEL
from horizon_writer import install,recover,programs
from fit_authority import learn


def main(mode):
    net,reader = latest()
    program,study = learn(reader)
    after,journal,report = install(net,reader,program)
    inputs = source('AUTHORITY_PLAN.md','induce_authority.py','fit_authority.py',
                    'change_generator.py','learn_authority.py','preimage_search.py',
                    'fit_preimage.py','preimage_cold.py','infer_pruning.py','pair_language.py',
                    'build_query.py','horizon_writer.py','extend_writer.py','short_write.py')
    event = dict(origin=MODEL,study=study,program=program,write=report,inputs=inputs)
    packet = dict(origin=MODEL,stage=30,weights=after.export(),state=report['state'],
                  journal=journal,trial=ident(event))
    pin = seal('reader30.holo',mode,packet)
    check(programs(recover(take('reader30.holo',pin)['weights']),30)==reader+[program],'Lost model')
    seal('discover30.holo',mode,dict(reader=pin,event=event))


if __name__=='__main__':
    main(argv[1])
