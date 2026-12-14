"""Promote a tested decision formula without a hand-authored question tree.

FRAME: bridge
CONSTRUCTION INPUTS: the frozen reader, virtual worlds and mutation grammar
VERIFICATION INPUTS: separate per-leaf enumerator, numerical retention, and rollback
CARRIER: catalytic_tape
REPRO: python -B run_inquiry_again.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn where to probe from unresolved error corrections
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite set queries and a fixed learned two-state discrepancy rule
"""
from sys import argv
from evidence import source,check,seal,ident,take
from reliable_cold import NEW,current
from construct_questions import propose,qualify
from extend_writer import write,recover,readout


def main(mode):
    net,reader = current()
    code,study = propose(reader)
    audit = qualify(reader,study)
    after,report = write(net,reader,code)
    inputs = source('INQUIRY_PLAN.md','learn_inquiry_again.py','future_questions.py',
                    'construct_questions.py','extend_writer.py','sensor_program.py',
                    'error_language.py','model_check.py','closure_rules.py',
                    'short_write.py','reliable_cold.py')
    event = dict(origin=NEW,study=study,audit=audit,write=report,inputs=inputs)
    packet = dict(origin=NEW,stage=23,weights=after.export(),state=report['state'],
                  trial=ident(event))
    pin = seal('reader23.holo',mode,packet)
    check(readout(recover(take('reader23.holo',pin)['weights']))==reader+[code],'Bad decode')
    seal('discover23.holo',mode,dict(reader=pin,event=event))


if __name__=='__main__':
    main(argv[1])
