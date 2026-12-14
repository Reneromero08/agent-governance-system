"""Write the probe program learned on the reader's earlier interventions.

FRAME: bridge
CONSTRUCTION INPUTS: reader 33, original protected readings and interventions on old response banks
VERIFICATION INPUTS: held view, protected readout, historical responses and atomic rollback
CARRIER: catalytic_tape
REPRO: python -B run_support.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use measured dependence to revise the inherited writer and generate smaller searches
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed response banks and finite deterministic observers with certified group tests
"""
from sys import argv
from evidence import ident,source,seal,check,take
from region_cold import latest,MODEL,TRAIN
from revise_writer import train,install
from horizon_writer import programs,recover


def main(mode):
    net,reader = latest()
    previous = take('discover33.holo',TRAIN)
    check(previous['reader']==MODEL,'Unexpected ancestry')
    protected = previous['event']['write']['protected'][0]
    code,study = train(net,reader)
    print('replay',code,study['learning'],flush=True)
    after,journal,report = install(net,reader,code,code,protected)
    inputs = source('SUPPORT_PLAN.md','learn_support.py','revise_writer.py','support_probe.py',
                    'region_cold.py','short_write.py','horizon_writer.py','extend_writer.py',
                    'packed_writer.py','../learning_to_bound_search/native_store.py')
    event = dict(origin=MODEL,study=study,program=code,write=report,inputs=inputs)
    packet = dict(origin=MODEL,stage=34,weights=after.export(),state=report['state'],
                  journal=journal,trial=ident(event))
    pin = seal('reader34.holo',mode,packet)
    check(programs(recover(take('reader34.holo',pin)['weights']),34)==reader+[code],
          'Cold installation failed')
    seal('discover34.holo',mode,dict(reader=pin,event=event))


if __name__=='__main__':
    main(argv[1])
