"""Diagnose a sensor-language failure and write the proposed representation.

FRAME: bridge
CONSTRUCTION INPUTS: reader 25, anonymous measured transcripts and finite transition grammar
VERIFICATION INPUTS: independent sensors, cold interpretation and complete family checks
CARRIER: catalytic_tape
REPRO: python -B run_law_growth.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, expand a sensor language from unexplained readings
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite commutative machines, known binary query and error interfaces
"""
from sys import argv
from evidence import check,source,ident,seal,take
from capacity_cold import MODEL,latest
from horizon_writer import install,recover,programs
from law_language import learn
from law_devices import calibration,PIN


def main(mode):
    net,reader = latest()
    observations,bills = zip(*calibration(),strict=True)
    program,study = learn(reader,6,observations)
    after,journal,report = install(net,reader,program)
    inputs = source('LAW_GROWTH_PLAN.md','law_language.py','law_devices.py',
                    'learn_law_growth.py','sensor_program.py','horizon_writer.py',
                    'capacity_cold.py','meter.py','extend_writer.py','short_write.py')
    event = dict(origin=MODEL,study=study,write=report,owner=PIN,inputs=inputs,
                 observations=observations,bills=bills)
    packet = dict(origin=MODEL,stage=26,weights=after.export(),state=report['state'],
                  journal=journal,trial=ident(event))
    pin = seal('reader26.holo',mode,packet)
    check(programs(recover(take('reader26.holo',pin)['weights']),26)==reader+[program],'Lost model')
    seal('discover26.holo',mode,dict(reader=pin,event=event))


if __name__=='__main__':
    main(argv[1])
