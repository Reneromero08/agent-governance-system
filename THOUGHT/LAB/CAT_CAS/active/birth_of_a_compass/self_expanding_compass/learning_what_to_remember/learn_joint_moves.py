"""Reuse the self-probe policy from reader 34 while installing a new repair program.

FRAME: bridge
CONSTRUCTION INPUTS: recovered programs, synthetic static comparisons and prior write limits
VERIFICATION INPUTS: independent replay, counters, protected readings and reversibility
CARRIER: catalytic_tape
REPRO: python -B run_joint_moves.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, revise a coordinate model with experimentally invisible joint changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary observation systems, supplied group oracle and linear projection language
"""
from sys import argv
from evidence import ident,source,seal,check,take
from support_cold import latest,MODEL,TRAIN
from revise_writer import install
from horizon_writer import programs,recover
from joint_fit import fit


def main(mode):
    net,reader = latest()
    previous = take('discover34.holo',TRAIN)
    check(previous['reader']==MODEL,'Unexpected ancestry')
    code,study = fit(reader)
    after,journal,report = install(net,reader,code,reader[34],640)
    inputs = source('JOINT_PLAN.md','learn_joint_moves.py','joint_changes.py','joint_fit.py',
                    'support_cold.py','revise_writer.py','support_probe.py','projected_machine.py',
                    'short_write.py','horizon_writer.py','extend_writer.py','build_query.py',
                    'sensor_program.py','law_language.py')
    event = dict(origin=MODEL,study=study,program=code,write=report,inputs=inputs)
    packet = dict(origin=MODEL,stage=35,weights=after.export(),state=report['state'],
                  journal=journal,trial=ident(event))
    pin = seal('reader35.holo',mode,packet)
    check(programs(recover(take('reader35.holo',pin)['weights']),35)==reader+[code],
          'Cold installation failed')
    seal('discover35.holo',mode,dict(reader=pin,event=event))


if __name__=='__main__':
    main(argv[1])
