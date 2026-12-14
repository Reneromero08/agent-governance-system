"""Post-selection physical checks and an independent decision tree audit.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_relay.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, compose reversible preparations at a certified observation limit
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite simulated relays with a supplied source coupling
"""
from collections import Counter
from itertools import product

from archive import check,ident
from relay_search import menu
from check_costs import validate
from trees import follow


def verify_word(box,word,op):
    # Rebuild each wire on individual bits without the packed permutation tables.
    # Exhaust both the fixture and all dirty bits, including at read time.
    moved = 0
    for x,y,r in product((0,1),(0,1),range(1<<box.k)):
        bits = [x,y]+[(r>>i)&1 for i in range(box.k)]
        original = bits.copy()
        def press(key):
            mask,j = box.wires[key]
            if mask:
                check(mask.bit_count()==1,'Only unit couplings')
                bits[j] ^= bits[mask.bit_length()-1]
            else:
                bits[j] ^= 1
        changed = False
        for b in word:
            press(b)
            changed |= bits[2:]!=original[2:]
        moved += int(changed)
        target = (op>>(2*x+y))&1
        check(bits[0]==x and bits[2:]==original[2:] and bits[1]^box.offset==target,
              'Failed disjoint bit simulation')
        check(box.live(x,y,r,word)==target,'Wrong phase output')
        for b in reversed(word):
            press(b)
        check(bits==original,'Failed disjoint inverse')
    return dict(states=4<<box.k,moved=moved)


def walk(t,d,plan,box,word=None,op=None):
    cols,commands = menu(t,op)
    paid = validate(cols,d,plan)
    check(bool(paid),'Cannot run incomplete policy')
    before = box.counts.copy()
    routes,types = [],Counter()
    for i in range(len(t[0])):
        def observe(j):
            action,ids = commands[j]
            types[action] += 1
            if action=='pool':
                value = max(t[b][i] for b in ids)
                return box.tape.read(value,(0,1,2,3),'pool')
            # The planning program receives one bit. No caller can pick
            # the initial loan, inspect a wire or request source alone.
            check(word is not None,'No prepared query')
            a,b = ids
            return box.live(t[a][i],t[b][i],(11*i+7*j)%(1<<box.k),word)
        leaf,route = follow(plan['tree'],observe)
        check(leaf==i and len(route)==paid[i],'Incorrect physical route')
        routes.append(route)
    delta = box.counts-before
    check(sum(types.values())==plan['bill'] and delta['live_reads']==types['relay'],'Wrong bill')
    return dict(rows=len(t[0]),bill=sum(paid),peak=max(paid),reads=dict(types),
                pulses=delta['live_pulses'],paths=ident(routes))
