"""Write the fitted residual constraint into an inherited response bank.

FRAME: bridge
CONSTRUCTION INPUTS: parent 31, generated binary examples and a supplied linear language
VERIFICATION INPUTS: independent checks on packed memory and deployed search
CARRIER: catalytic_tape
REPRO: python -B run_loan.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer redundant paid information and reuse it during search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: structured history, fixed noise limit and supplied residual coding language
"""
from sys import argv
from evidence import check,ident,source,take,seal
from union_cold import latest,MODEL
from horizon_writer import install,recover,programs
from fit_loan import fit


def main(mode):
    net,reader = latest()
    program,study = fit()
    study['model'] = ident(reader)
    print('induced',program,study['count'],'excluded',flush=True)
    after,journal,report = install(net,reader,program)
    inputs = source('LOAN_PLAN.md','learn_loan.py','fit_loan.py','union_cold.py','verify_reader.py',
                    'horizon_writer.py','extend_writer.py','short_write.py')
    event = dict(origin=MODEL,study=study,program=program,write=report,inputs=inputs)
    packet = dict(origin=MODEL,stage=32,weights=after.export(),state=report['state'],
                  journal=journal,trial=ident(event))
    pin = seal('reader32.holo',mode,packet)
    check(programs(recover(take('reader32.holo',pin)['weights']),32)==reader+[program],
          'Incorrect write')
    seal('discover32.holo',mode,dict(reader=pin,event=event))


if __name__=='__main__':
    main(argv[1])
