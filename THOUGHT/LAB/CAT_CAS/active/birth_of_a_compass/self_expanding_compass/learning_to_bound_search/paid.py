"""Pay for observations using only sealed choices, with the original verifier.

FRAME: readout
OFF-FRAME: task sessions certify one forced answer or abstain
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn an executable rule for the cost of continued inquiry and use it to revise search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite deterministic reply tables and paid tests in an independent synthetic suite
"""
from sys import argv
from journal import check,load,emit,ident,source
from trees import follow
from public_suite import population,scrub,public_table,PINS,PUBLIC,v

PLANS = 'b25244d945b1a9c43fbbef884250d551f0709105c6134af32c52697ec6c65ef5'


def consume(record,method):
    def play(description,session):
        pub = scrub(description)
        t,d = public_table(pub)
        key = record['templates'][ident(pub)]
        check(key==ident([t,d]),'Mismatched public interface')
        page = record['geometries'][key]
        def ask(i):
            return v._overlap_of_response(pub,session.probe_coupling(i))
        live = list(range(len(t[0])))
        if method in ('strict','early'):
            for i in page['fixed'][method]:
                reply = ask(i)
                live = [h for h in live if t[i][h]==reply]
                if method=='early' and len(live)==1:
                    break
        else:
            plan = page['choices'][method]['plan']
            if plan['tree'] is None:
                session.abstain('no_complete_plan')
                return
            choice,route = follow(plan['tree'],ask)
            live = [h for h in live if all(t[i][h]==x for i,x in route)]
            check(choice in live and len(route)<=d,'Missing row')
        if len(live)!=1 or live[0]==len(t):
            session.abstain('ambiguous_or_empty')
            return
        check(session.remaining_budget()>=v._read_cost_needed(pub),'Missing decoding reserve')
        session.certify(v._decode_from_certified(pub,session,live[0]))
    return play


def test(mode):
    record = load('plans.holo',PLANS)
    check((record['public'],record['pins'])==(PUBLIC,PINS),'Public digest changed')
    tasks = population()
    methods = dict(entropy=v.policy_explicit_entropy_planner,scan=v.policy_row_order_budgeted)
    for name in ('strict','early','greedy','plain','analytic','revised'):
        methods[name] = consume(record,name)
    scores = {}
    for name,fn in methods.items():
        s = v.evaluate_policy(tasks,fn,name)
        print(name,s['solvable_exact'],s['impossible_abstained'],s['false_certificates'],
              s['total_spent'],s['total_couplings'],s['total_reads'],s['tape_restored'])
        check(s['tape_restored']==s['tape_mutated']=='36/36' and not s['false_certificates'],
              'Bad answer or invalid tape')
        scores[name] = s
    check(scores['entropy']['total_spent']==150,'Original reference changed')
    emit('paid.json',mode,dict(plans=PLANS,sources=source('paid.py','public_suite.py','trees.py'),
                               scores=scores))


if __name__=='__main__':
    test(argv[1])
