"""Check the original blind suite after authenticating the complete plans.

FRAME: readout
OFF-FRAME: session certificates are scored by the original independent verifier
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to construct new questions from individual sensor responses
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite synthetic sensor banks with a supplied composition interface
"""
from sys import argv
from probe_history import check,load,emit,source
from public_models import PUBLIC,SUITE,VERIFY,scenarios
from transactions import interface
import verify_suite_v3 as judge

BOOK = 'cf3425e9d9d3ebb57f26b5f5311694fc3ddc20c30f5d018aef7787e277a56a5d'


def test(mode):
    check(__debug__,'Verifier assertions needed')
    book = load('sealed.holo',BOOK)
    check(book['pins']==[SUITE,VERIFY,PUBLIC],'Changed population')
    strategies = {'reference':judge.policy_exact_adaptive_planner,
                  'supplied_fixed':judge.policy_nonadaptive_best_decoder}
    for name in ('primitive','balanced','revised','permuted','literal','always'):
        strategies[name] = interface(book,name)
    results = {}
    for name,fn in strategies.items():
        # Each run receives a fresh population. Never expose private fields
        # to any policy or emit a per-task receipt.
        score = judge.evaluate_policy(scenarios(),fn,name)
        check(score['total_spent']<=score['total_budget_cap'] and
              score['tape_restored']==score['tape_mutated']=='36/36','Unrestored or excess')
        print(name,score['solvable_exact'],score['impossible_abstained'],
              score['false_certificates'],score['total_spent'],
              [(v['solv_ok'],v['spent']) for v in score['by_family'].values()],flush=True)
        results[name] = score
    emit('paid.holo',mode,dict(plans=BOOK,results=results,
                               sources=source('public_models.py','transactions.py','paid_v3.py')))


if __name__=='__main__':
    test(argv[1])
