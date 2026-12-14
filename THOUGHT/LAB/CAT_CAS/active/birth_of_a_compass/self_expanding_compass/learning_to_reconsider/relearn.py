"""Reconstruct required distinctions by tracing the executed root decision.

FRAME: bridge
CONSTRUCTION INPUTS: prior program, archived development tree, synthetic changes to its meter alphabet
VERIFICATION INPUTS: unseen sensor wirings and signed groups outside calibration
CARRIER: catalytic_tape
REPRO: python -B run_decoder.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, revise the rule for accepting evidence from inherited preparations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite symbolic meters and reversible relays
"""
from sys import argv
from archive import check,emit,load,ident,source
from cold import DEV
from relay_cold import recover,FIT,NINTH
from relay_search import menu
from slots_new import install,reopen,instructions
from acceptance import training,validate,FIELDS


def leaves(node):
    if type(node)==int:
        return [node]
    return [i for _,child in node[1] for i in leaves(child)]


def train(mode):
    net,code = recover()
    op = code[-1][0]
    original, = load('development.holo',DEV)['main']['open']
    t = original['t']
    chosen = load('calibration.holo',FIT)['event']['discovery']['plans'][str(op)]
    j,edges = chosen['tree']
    cols,controls = menu(t,op)
    name,(a,b) = controls[j]
    check(name=='relay' and sorted(leaves(chosen['tree']))==list(range(len(t[0]))),'Wrong root')
    routes = [(2*t[a][i]+t[b][i],branch) for branch,node in edges for i in leaves(node)]
    want = [(op>>i)&1 for i in range(4)]
    check(set(routes)==set(enumerate(want)) and all(cols[j][i]==branch for branch,node in edges
          for i in leaves(node)),'Rehearsal does not constrain every public fixture')
    rule,log = training(want,routes)
    validation = validate(rule,want,routes)
    event = dict(log=log,fields=FIELDS,routes=routes,validation=validation,root=j,
                 want=want,code=rule,earlier=ident(code),sources=source('acceptance.py','relearn.py'))
    print('new rule',rule,log['metrics'],log['history'],validation,flush=True)
    write = install(net,10,rule)
    pin = emit('reader10.holo',mode,dict(stage=10,origin=NINTH,trial=ident(event),
                                        weights=net.export(),state=write['installed']))
    check(write['rollback']==write['ancestor'] and
          instructions(reopen(load('reader10.holo',pin)['weights']),10)==code+[rule],
          'Changed parent or child')
    emit('decision.holo',mode,dict(origin=NINTH,calibration=FIT,development=DEV,
                                   reader=pin,write=write,event=event))


if __name__=='__main__':
    train(argv[1])
