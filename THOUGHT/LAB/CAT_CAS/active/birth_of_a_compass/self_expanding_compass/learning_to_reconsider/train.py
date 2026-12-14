"""Install each accepted revision before proposing its successor.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B reproduce.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, revise inherited search from its own unresolvable branches
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite anonymous incidence tables with a supplied joint actuator
"""
from sys import argv
from archive import check,emit,ident,load,source,PINS
from recover_stop import sixth,SIXTH
from slots_new import install,instructions,reopen
from revise import cycle


def train(mode):
    net,prior = sixth()
    pin = SIXTH
    snapshots = []

    def install_validated(edits,event):
        nonlocal net,pin
        stage = 7+len(edits)
        check(event['validation']['after'][:2]<event['validation']['before'],'No validation')
        check(instructions(net,stage-1)==prior+edits,'Stale actuator')
        write = install(net,stage,event['code'])
        check(write['ancestor']==write['rollback'],'Bad restoration')
        path = 'reader'+str(stage)+'.holo'
        packet = dict(origin=pin,stage=stage,trial=ident(event),weights=net.export(),
                      state=write['installed'])
        pin = emit(path,mode,packet)
        copied = load(path,pin)
        check(ident(copied['weights'])==write['installed'],'Altered neural evidence')
        net = reopen(copied['weights'])
        read = instructions(net,stage)
        check(read[:7]==prior,'Changed earlier actions')
        snapshots.append(dict(stage=stage,pin=pin,event=ident(event),parent=copied['origin'],write=write))
        print('installed',stage,'gradients',write['gradients'],flush=True)
        return read[7:]

    main = cycle(prior,inherit=install_validated)
    ordering = cycle(prior,restricted=True)
    check(main['pop']==ordering['pop'],'Different stream')
    print('terminal',main['reason'],main['edits'],main['final'],ordering['final'],flush=True)
    emit('development.holo',mode,dict(origin=SIXTH,pins=PINS,installed=snapshots,reader=pin,main=main,
         ordering=ordering,sources=source('archive.py','register.py','revise.py','train.py','METHOD.md')))


if __name__=='__main__':
    train(argv[1])
