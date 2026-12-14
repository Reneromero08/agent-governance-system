"""Preserve the independent fixtures and rescore without importing the case owner's files.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B neon_transfer.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use role checks on independently authored panels
BRANCH_STATUS: OPEN
OFF_MOONSHOT: independent panel handoff with paid sensor checks
"""
from sys import argv
from evidence import check,ident,take,seal,source
from meter import World
from guard_verify import evaluator
from neon_transfer import grade,owner,SOURCE

CHECK = 'a0a88346b815bc5623790ee946a87b81fda730473ab300aa091a64f0b5817e26'


def main(mode):
    result = take('neon_transfer.holo',CHECK)
    check(result['test']==SOURCE and result['scripts']==source(*result['scripts']),'Changed code')
    if mode=='record':
        module,rows = owner()
        check(ident(rows)==result['original'],'Changed handoff')
        fixtures = []
        for task in rows:
            world = module.build_independent_world(task['family'],task['n'],task['seed'])
            fixtures.append([world.columns,world.want,None if world.columns is world.next
                             else world.next])
        packet = dict(source=SOURCE,scores=CHECK,fixtures=fixtures)
    else:
        packet = take('neon_panels.holo',
                      '7fe81c155230b451b7b9af66d7cee162d8afc9c6ae639715f09826bdc244a416')
    check(packet['source']==SOURCE and packet['scores']==CHECK,'Wrong owner')
    for fields,case in zip(packet['fixtures'],result['cases'],strict=True):
        world = World(*fields)
        check(world.digest==case['stamp'],'Unknown case')
        _,n,seed = case['task']
        truth,answer = evaluator(world)
        for arm,run in case['runs'].items():
            check(grade(run,truth,answer,(n*n+1)//2,seed,arm)==case['scores'][arm],
                  'Reconstructed verdict changed')
    seal('neon_panels.holo',mode,packet)


if __name__=='__main__':
    main(argv[1])
