"""Recover each new program from its own neural state and audit the prior state.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B play.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to change which histories can share an action
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous panels with binary calibration feedback
"""
from sys import argv
from evidence import take,seal,check,ident
from decision_cold import TENTH,reopen_decision
from slots_new import instructions,reopen
from recover_menu import compare

ELEVEN = '22a775867988a565a9228d3a884f84c9634172c97e51ae19de00627af85361d4'
FIT11 = '9d8e647d325117483b866996528d16b04caef855be930e8c059883ae2efbb104'


def recover(stage,pin,parent):
    packet = take('reader'+str(stage)+'.holo',pin)
    check(packet['stage']==stage and packet['origin']==parent and
          packet['state']==ident(packet['weights']),'Bad handoff')
    net = reopen(packet['weights'])
    return net,instructions(net,stage)


def eleven():
    return recover(11,ELEVEN,TENTH)


def audit(stage,pin,parent,name,fit,prior):
    trial = take(name,fit)
    net,code = recover(stage,pin,parent)
    log = compare(net,*prior(),stage)
    event = trial['event']
    write = trial['write']
    check(ident(event)==take('reader'+str(stage)+'.holo',pin)['trial'] and
          code[-1]==event['code'] and ident(code[:-1])==event['previous'] and
          write['rollback']==write['ancestor']==log['ancestor'] and
          write['installed']==ident(net.export()) and trial['pin']==pin,'Provenance failure')
    print(stage,log['preserved'],log['max_error'],flush=True)
    return dict(reader=pin,parent=parent,fit=fit,retention=log,program=ident(code))


if __name__=='__main__':
    seal('retention11.holo',argv[1],audit(11,ELEVEN,TENTH,'memory.holo',FIT11,reopen_decision))
