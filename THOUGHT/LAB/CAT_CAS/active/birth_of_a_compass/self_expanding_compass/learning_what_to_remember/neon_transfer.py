"""Keep both sealed readers fixed on the other case owner's independent test.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B neon_transfer.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use role checks on independently authored panels
BRANCH_STATUS: OPEN
OFF_MOONSHOT: independent panel handoff with paid sensor checks
"""
import json
from collections import Counter,defaultdict
from importlib.util import spec_from_file_location,module_from_spec
from itertools import combinations
from random import Random
from sys import argv
from evidence import ROOT,digest,check,ident,take,seal,source
from sensor_switch import apparatus
from messages import policy
from guard_verify import evaluator,certify
from guard_sense import predict,ARMS
from guard_cold import thirteen,THIRTEEN,TWELVE,twelve

SOURCE = 'ebbe913ea618619946f2d9072b294fba4ec118967961f6a124ec65c0bef87f2f'
FOLDER = ROOT.parents[1]/'neon_compass_aids'/'knowability_bridge'
NAME = 'compass_reader12_cold_handoff'


def owner():
    filename = FOLDER/(NAME+'.py')
    check(digest(filename.read_bytes())==SOURCE,'Independent source changed')
    spec = spec_from_file_location('handoff',filename)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    book = json.loads((FOLDER/(NAME+'_results.json')).read_bytes())
    check(book['reader12_digest']==TWELVE and len(book['worlds'])==24,'Wrong case owner')
    return module,book['worlds']


def collect(world,seed,cap,limit,code,arm):
    n = world.n
    ask,loan = apparatus(world,cap,seed)
    calls = []
    def record(i,j):
        bit = ask(i,j)
        calls.append((i*3*n+j)*2+bit)
        return bit
    result = predict(n,cap,seed,code,arm,record)
    result['calls'] = calls
    result['loan'] = loan()
    result['plan'] = policy(result['state']['positive'],n,code[-4],code[-3],limit)
    check(len(result['plan']['ranks'])<=limit,'Storage overflow')
    return result


def grade(run,truth,answer,cap,seed,arm):
    score = certify(truth,answer,run,cap,arm)
    n = len(truth)
    rng = Random(909091+seed)
    missed = future = 0
    for i,code in enumerate(run['plan']['codes']):
        rank = run['plan']['ranks'][code]
        for _ in range(8):
            menu = rng.sample(range(n),3)
            possible = max(truth[i][j] for j in menu)
            future += possible
            missed += possible-truth[i][min(menu,key=rank.index)]
    score.update(future=future,missed_three=missed,
                 perfect=int(score['perfect'] and not missed and score['possible']>0))
    return score


def main(mode):
    module,rows = owner()
    _,old = twelve()
    _,code = thirteen()
    check(code[:-1]==old,'Different rollback')
    data = []
    totals = defaultdict(Counter)
    for row in rows:
        family,n,seed,cap,limit = (row[k] for k in ('family','n','seed','cap','limit'))
        check(module.score_world_cold(family,n,seed,old)==row,'Original score changed')
        world = module.build_independent_world(family,n,seed)
        runs = {arm:collect(world,seed,cap,limit,code,arm) for arm in ARMS}
        truth,answer = evaluator(world)
        scores = {arm:grade(run,truth,answer,cap,seed,arm) for arm,run in runs.items()}
        for arm,model in [('old','learned'),('literal','prior')]:
            before = row['arms'][model]
            res = scores[arm]
            for local,key in zip(('perfect','missed','missed_three','wrong','paid','inferred',
                                    'messages','future','possible'),('perfect','lost_2way',
                                    'missed_3way','wrong_inferences','paid','derived','messages_used',
                                    'future_3way','possible_2way'),strict=True):
                check(res[local]==before[key],'Mismatched independent grade')
        group = family if family.endswith('asymmetric') else 'symmetric'
        for arm,score in scores.items():
            totals[group+'_'+arm].update(score)
        data.append(dict(task=(family,n,seed),stamp=world.digest,runs=runs,scores=scores))
    for key,t in sorted(totals.items()):
        print(key,*[t[x] for x in ('perfect','wrong','missed','missed_three','paid','inferred')])
    seal('neon_transfer.holo',mode,dict(old=TWELVE,new=THIRTEEN,test=SOURCE,original=ident(rows),
         cases=data,totals=dict(totals),scripts=source('neon_transfer.py','guard_sense.py',
         'guard_verify.py','meter.py','apply_audit.py','sensor_switch.py','messages.py')))


if __name__=='__main__':
    main(argv[1])
