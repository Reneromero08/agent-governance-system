"""Fit on static dials, then install one instruction in the inherited network.

FRAME: bridge
CONSTRUCTION INPUTS: synthetic dial calibration, earlier sensors, membership feedback and writable weights
VERIFICATION INPUTS: cold readback, historical tasks and unseen shifts
CARRIER: catalytic_tape
REPRO: python -B run_turns.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to expand an inherited family of invisible actions by composition
BRANCH_STATUS: OPEN
OFF_MOONSHOT: paired binary registers with supplied arithmetic and an exact counterexample interface
"""
from sys import argv
from evidence import ident,source,seal,check,take
from joint_cold import latest,MODEL
from blend_writer import install,decode_all
from horizon_writer import recover
from turn_fit import fit


def main(mode):
    parent,reader = latest()
    code,study = fit(reader)
    after,journal,report = install(parent,reader,code)
    inputs = source('TURN_PLAN.md','learn_turns.py','turn_fit.py','turn_program.py','blend_writer.py',
                    'joint_cold.py','joint_changes.py','revise_writer.py','support_probe.py',
                    'projected_machine.py','short_write.py','horizon_writer.py','extend_writer.py',
                    'build_query.py','sensor_program.py','law_language.py')
    event = dict(origin=MODEL,study=study,program=code,write=report,inputs=inputs)
    packet = dict(origin=MODEL,stage=36,weights=after.export(),state=report['state'],
                  journal=journal,trial=ident(event),views=report['views'])
    pin = seal('reader36.holo',mode,packet)
    fresh = take('reader36.holo',pin)
    check(decode_all(recover(fresh['weights']),fresh['views'])==reader+[code],'Cold read failed')
    seal('discover36.holo',mode,dict(reader=pin,event=event))


if __name__=='__main__':
    main(argv[1])
