"""Install the selected question construction in the reader 32 response bank.

FRAME: bridge
CONSTRUCTION INPUTS: frozen parent, generated practice histories and projection language
VERIFICATION INPUTS: held-out devices, legacy responses, independent rank tests and rollback
CARRIER: catalytic_tape
REPRO: python -B run_regions.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, induce a question generator from a local separation bound
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two-law families selected by a supplied geometric test and at most two errors
"""
from sys import argv
from evidence import check,ident,seal,source,take
from loan_cold import current,NET
from packed_writer import install
from horizon_writer import recover,programs
from fit_regions import learn


def main(mode):
    net,reader = current()
    code,study = learn(reader)
    after,journal,report = install(net,reader,code)
    inputs = source('REGION_PLAN.md','region_questions.py','fit_regions.py','learn_regions.py',
                    'isolate_rivals.py','build_query.py','capacity_grammar.py','fit_preimage.py',
                    'preimage_search.py','loan_cold.py','horizon_writer.py','short_write.py',
                    'extend_writer.py','packed_writer.py')
    event = dict(origin=NET,study=study,program=code,write=report,inputs=inputs)
    packet = dict(origin=NET,stage=33,weights=after.export(),state=report['state'],
                  journal=journal,trial=ident(event))
    pin = seal('reader33.holo',mode,packet)
    check(programs(recover(take('reader33.holo',pin)['weights']),33)==reader+[code],
          'Installed program drift')
    seal('discover33.holo',mode,dict(reader=pin,event=event))


if __name__=='__main__':
    main(argv[1])
