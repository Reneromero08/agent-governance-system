"""Stateless callbacks. No task identifier, history log or grader is needed.

FRAME: bridge
CONSTRUCTION INPUTS: closed static codes, group response law and permitted stage arguments
VERIFICATION INPUTS: withheld first-stage transcript and case owner verdicts after play
CARRIER: catalytic_tape
REPRO: python -B run_five.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, transfer the joint memory test to an independent two-stage evaluation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite B4 and D16 games with shared tables and one message
"""
from evidence import check


def codecs(data):
    codes = {}
    for name,book in data['b4'].items():
        codes[name] = ({(p,r):m for p,r,m in book['send']},book['static'])
    d = data['d16']
    assignment = {i:m for m,group in enumerate(d['upper']) for i in group}
    enc = {(p,r):assignment[i] for p,r,i in d['send']}
    dec = [(d['wins'][group[0]],sorted(set().union(*(d['cells'][j] for j in group))))
           for group in d['upper']]
    codes['dihedral'] = enc,dec
    return codes


def policy(data,groups,joint):
    # Separate immutable lookup tables. No callback stores previous input.
    route = data['route']
    codes = codecs(data)
    senders = {key:item[0] for key,item in codes.items()}
    decoders = {key:item[1] for key,item in codes.items()}
    masks = sorted(set(map(tuple,data['d16']['wins'])))
    d_send = {}
    for p,r,i in data['d16']['send']:
        m = masks.index(tuple(data['d16']['wins'][i]))
        check(d_send.setdefault(p,m)==m,'Reply leaked into routing')
    check(len(masks)==10 and max(route['send'])<32,'Route width')

    def scope(family,group):
        if group=='D16':
            return 'dihedral'
        return 'balanced' if family=='b4_balanced_joint' else 'all'

    def send(family,group,p,r):
        if joint:
            return senders[scope(family,group)][p,r]
        return route['send'][p] if group=='B4' else d_send[p]

    def choose(family,group,m,menu):
        if joint:
            allowed,_ = decoders[scope(family,group)][m]
        elif group=='B4':
            ranking = route['order'][m]
            return min(range(len(menu)),key=lambda j:ranking.index(menu[j]))
        else:
            allowed = masks[m]
        return next((j for j,p in enumerate(menu) if p in allowed),'IMPOSSIBLE')

    def decide(family,group,m,menu,j,r):
        votes,replies = groups[group]
        options = (decoders[scope(family,group)][m][1] if joint else range(len(votes)))
        outcomes = {votes[f] for f in options if replies[f][menu[j]]==r}
        check(outcomes and (not joint or len(outcomes)==1),'Bad decoder')
        return next(iter(outcomes)) if len(outcomes)==1 else 'IMPOSSIBLE'

    return send,choose,decide
