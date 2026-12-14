"""Execute the next round from the first saved weight bytes alone.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn an executable rule for the cost of continued inquiry and use it to revise search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite deterministic reply tables and paid tests in an independent synthetic suite
"""
from sys import argv
from journal import emit,load,source,check,ident
from native_store import reopen,old_code,store,programs,parent
from bound_revision import revise

FIRST = 'f2c9d5552f95b5daa210c880a4f7700d1986030bdd337314a9bf99196d9489f3'


def inherited():
    x = load('reader1.holo',FIRST)
    check(x['stage']==1 and x['origin']==parent.PIN and x['state']==ident(x['weights']),'Archive')
    m = reopen(x['weights'])
    law, = programs(m,1)
    return m,law


def train(mode):
    model,law = inherited()
    result = revise(old_code(model),law)
    print('work',sum(result['reference'][:result['fit']]),'top',result['ranking'][0][:2],
          'validation',sum(result['reference'][result['fit']:]),sum(result['validation']),
          'excess',result['waste'],'overcharges',[b['overcharges'] for b in result['books']])
    result['write'] = store(model,2,result['choice'])
    result['sources'] = source('trees.py','journal.py','native_store.py','bound_revision.py',
                               'learn_again.py','apprentice.py')
    trial = emit('revision.holo',mode,result)
    emit('reader2.holo',mode,dict(weights=model.export(),stage=2,origin=FIRST,
                                  trial=trial,state=ident(model.export())))


if __name__=='__main__':
    train(argv[1])
