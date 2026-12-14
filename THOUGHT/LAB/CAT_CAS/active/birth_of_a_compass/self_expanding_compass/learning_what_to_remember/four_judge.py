"""Replay the sealed actions under the suite owner's evaluator and published controls.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_four.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, cold five-bit selection in an independently authored public suite
BRANCH_STATUS: OPEN
OFF_MOONSHOT: public bridge test with one paid follow-up action
"""
from sys import argv
from evidence import check,ident,take,source,seal
from four_link import tasks,PUBLIC
import verify_suite_v4 as owner

ORDERS = '6b40df92574c6e167e8f26bc90dbf907570c93aabcc870900364aa3b42cd9a42'
DELIVERED = '3cb82e5d4d01f867862161ad7a1c10179335529067dbfcbcf94e8a52bc2f5580'


def grade(items,orders,deliveries,arm):
    data = iter(zip(orders,deliveries,strict=True))
    def frozen(view,session):
        address,entry = next(data)
        row = entry[arm]
        check(address['public']==ident(view) and address['choices'][arm]==row['menu'],'Rerouting')
        reply = session.query_menu(row['menu']) if row['menu'] is not None else None
        check(ident(reply)==row['reply'],'Receipt changed')
        d = row['decision']
        if d['action']=='certify':
            session.submit_certificate(d['bit'])
        else:
            session.abstain(d['reason'])
        check(session.decision==d,'Modified answer')
    verdict = owner.evaluate_policy(items,frozen,arm)
    check(next(data,None) is None,'Incomplete replay')
    return verdict


def main(mode):
    orders = take('four_choice.holo',ORDERS)
    landed = take('four_play.holo',DELIVERED)
    check(orders['public']==PUBLIC and landed['orders']==ORDERS,'Provenance')
    items = tasks()
    scores = [grade(items,orders['orders'],landed['landed'],arm)
              for arm in ('cold','restricted','fixed','permuted','literal')]
    for name,fn in [('author_fixed',owner.policy_confidence_summary_fixed),
                    ('author_exact',owner.policy_exact_memory_planner)]:
        scores.append(owner.evaluate_policy(items,fn,name))
    for row in scores:
        check(row['tape_mutated']==row['tape_restored']=='36/36','Tape error')
        print(row['policy'],row['solvable_exact'],row['impossible_abstained'],
              row['false_certificates'],row['total_spent'],
              [v['solv_ok'] for v in row['by_family'].values()],flush=True)
    menu = []
    for task,address in zip(items,orders['orders'],strict=True):
        v = task.public_view()
        if address['kind']=='B4':
            options = [int(owner._b4_resolves_pair(tuple(v['stage1_probe']),tuple(p)))
                       for p in v['stage2_menu']]
            menu.append(dict(code=address['message'],options=options,
                             chosen=address['choices']['cold']))
    seal('four_result.holo',mode,dict(scores=scores,choices=ORDERS,decisions=DELIVERED,
                                      source=source('four_judge.py'),b4=menu))


if __name__=='__main__':
    main(argv[1])
