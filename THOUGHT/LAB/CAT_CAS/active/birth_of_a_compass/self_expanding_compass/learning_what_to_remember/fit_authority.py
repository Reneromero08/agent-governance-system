"""Simulate both continuing and reversing earlier procedure changes.

FRAME: bridge
CONSTRUCTION INPUTS: abstract permission, inherited procedures and new virtual experiments
VERIFICATION INPUTS: fresh metered devices, complete paired forecasts and older frozen panels
CARRIER: catalytic_tape
REPRO: python -B run_authority.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when changing question generators preserves a guarantee
BRANCH_STATUS: OPEN
OFF_MOONSHOT: supplied arithmetic and strategy language with two inversions
"""
from itertools import product
from evidence import check,ident
from fit_preimage import virtual,evaluate
from build_query import Bank
from change_generator import Switch
from capacity_grammar import prices
from induce_authority import induce


def learn(reader):
    trigger,facts = induce(reader)
    check(trigger==[3,1,0,0,0] and reader[25][5]==3,'Unverified trigger')
    pools = virtual(reader,41830051,48)
    choices = list(product(range(2),range(5),range(5)))
    table = {p:[0]*5 for p in choices}
    bank = []
    for pool in pools:
        for n,k,log,rows in pool:
            m = Bank(reader,n,rows)
            mass = sum(x.bit_count()*v for x,v in zip(m.start,prices(m.rec,k)[1:],strict=True))
            cache = {}
            prior = None
            history = []
            for p in choices:
                driver = Switch(reader,m,trigger+list(p),k,cache)
                ok,solved,neg,tree = evaluate(driver,m.start,set(dict(log)),k)
                if prior is None:
                    prior = ok
                check(ok==prior,'Changed protected guarantee')
                item = [ok,1000000*solved//mass,1000000*neg//mass,
                        -sum(driver.cost[:2]),-driver.counts[1]]
                history.append((p,item,ident(tree)))
                table[p] = [x+y for x,y in zip(item,table[p],strict=True)]
            bank.append((len(cache),ident(history)))
    best = max(choices,key=table.get)
    print('switch',best,table[best],'prior',table[choices[0]],flush=True)
    return trigger+list(best),dict(model=ident(reader),authority=facts,roots=pools,
                    scores=sorted(table.items()),value=table[best],cache=bank)
