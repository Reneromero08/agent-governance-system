"""Fit the partial bound and its traversal. Install the selected program in reader 27.

FRAME: bridge
CONSTRUCTION INPUTS: parent reader and internal planning games
VERIFICATION INPUTS: separate demonstrations, direct grading and proof of the veto
CARRIER: catalytic_tape
REPRO: python -B run_generation.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to construct questions from a capacity invariant
BRANCH_STATUS: OPEN
OFF_MOONSHOT: supplied partial assignment language, binary queries, two inversions
"""
from sys import argv
from evidence import check,source,ident,seal,take
from law_cold import current,NET
from horizon_writer import install,recover,programs
from infer_pruning import train_gate
from fit_generation import fit


def main(mode):
    net,reader = current()
    gate,facts = train_gate(reader)
    program,study = fit(reader,gate)
    after,journal,report = install(net,reader,program)
    inputs = source('GENERATION_PLAN.md','build_query.py','infer_pruning.py','fit_generation.py',
                    'learn_generation.py','sensor_program.py','horizon_writer.py','law_language.py',
                    'law_cold.py','capacity_grammar.py','extend_writer.py','short_write.py')
    event = dict(origin=NET,study=study,gate=facts,program=program,write=report,inputs=inputs)
    packet = dict(origin=NET,stage=27,weights=after.export(),state=report['state'],
                  journal=journal,trial=ident(event))
    pin = seal('reader27.holo',mode,packet)
    check(programs(recover(take('reader27.holo',pin)['weights']),27)==reader+[program],'Lost model')
    seal('discover27.holo',mode,dict(reader=pin,event=event))


if __name__=='__main__':
    main(argv[1])
