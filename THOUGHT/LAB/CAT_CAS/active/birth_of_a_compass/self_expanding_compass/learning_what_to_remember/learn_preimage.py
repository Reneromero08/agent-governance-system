"""Write the conditional proposal strategy into reader 29.

FRAME: bridge
CONSTRUCTION INPUTS: reader 28, virtual openings and hypothetical reply trees
VERIFICATION INPUTS: cold read, certified counting law and separate held-out evaluation
CARRIER: catalytic_tape
REPRO: python -B run_preimage.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, invert learned sensor machines to construct separating questions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite fold machines, supplied ranking operators and two inversions
"""
from sys import argv
from evidence import check,source,ident,seal,take
from inverse_cold import current,NET
from horizon_writer import install,recover,programs
from fit_preimage import learn


def main(mode):
    net,reader = current()
    program,study = learn(reader)
    after,journal,report = install(net,reader,program)
    inputs = source('PREIMAGE_PLAN.md','pair_language.py','learn_preimage.py','preimage_search.py',
                    'fit_preimage.py','build_query.py','inverse_language.py','packed_inverse.py',
                    'sensor_program.py','horizon_writer.py','law_language.py',
                    'inverse_cold.py','extend_writer.py','short_write.py')
    event = dict(origin=NET,study=study,program=program,write=report,inputs=inputs)
    packet = dict(origin=NET,stage=29,weights=after.export(),state=report['state'],
                  journal=journal,trial=ident(event))
    pin = seal('reader29.holo',mode,packet)
    check(programs(recover(take('reader29.holo',pin)['weights']),29)==reader+[program],'Lost model')
    seal('discover29.holo',mode,dict(reader=pin,event=event))


if __name__=='__main__':
    main(argv[1])
