"""Act only at the previously sealed address, then freeze decisions without any grader.

FRAME: bridge
CONSTRUCTION INPUTS: frozen reader, prior stored action records and public challenge inputs
VERIFICATION INPUTS: external grader only after commitment, paid replies after choice
CARRIER: catalytic_tape
REPRO: python -B run_four.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, cold five-bit selection in an independently authored public suite
BRANCH_STATUS: OPEN
OFF_MOONSHOT: public bridge test with one paid follow-up action
"""
from sys import argv
from evidence import take,seal,check,ident,source
from four_link import tasks,BlindSessionV4,PUBLIC
from four_choice import ARMS,decode_options,signed


def number(x):
    if type(x) in (int,bool) and x in (0,1):
        return int(x)
    if type(x) is str and x in ('0','1'):
        return int(x)
    if isinstance(x,dict):
        for k in ('bit','target_bit','target','value','reply','answer'):
            if k in x:
                return number(x[k])
    return None


def restricted(probe,reply):
    # The code depends on the first action alone. Without its reply every
    # frame can have produced that code. Retain all such possibilities.
    lib = signed()
    group = lib.group(4)
    readings = lib.replies(probe,group,list(map(lib.inverse,group)))
    votes = {int(f[0]*f[1]>0) for f,r in zip(group,readings,strict=True) if r==reply}
    return next(iter(votes)) if len(votes)==1 else None


def run(view,session,choice,arm):
    bit = None
    reply = None
    j = choice['choices'][arm]
    if j is not None:
        reply = session.query_menu(j)
        probe = view['stage2_menu'][j]
        if choice['kind']=='public_coset':
            # The independent challenge supplies the routing table.
            if view['meta']['menu_unlock_cosets'][probe]==choice['message']:
                bit = number(reply)
        elif arm=='restricted':
            bit = restricted(tuple(probe),tuple(reply))
        else:
            reading, = decode_options(tuple(view['stage1_probe']),
                                      tuple(view['stage1_reply']),[tuple(probe)])
            options = reading[tuple(reply)]
            if len(options)==1:
                bit = next(iter(options))
    if bit is None:
        session.abstain()
    else:
        session.submit_certificate(bit)
    value = session.decision
    check(value['spent']==int(j is not None) and value['tape_mutated'] and
          value['tape_restored'],'Unrestored decision')
    return dict(menu=j,reply=ident(reply),decision=value)


def main(mode,pin):
    data = take('four_choice.holo',pin)
    check(data['public']==PUBLIC and data['source']==source(*data['source']),'Wrong address book')
    landed = []
    for task,choice in zip(tasks(),data['orders'],strict=True):
        view = task.public_view()
        check(choice['public']==ident(view),'Changed case')
        landed.append({name:run(view,BlindSessionV4(task),choice,name) for name in ARMS})
    seal('four_play.holo',mode,dict(orders=pin,landed=landed))


if __name__=='__main__':
    main(*argv[1:])
