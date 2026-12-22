"""Post hoc access bounds from complete inventories. No policy search.

FRAME: readout
OFF-FRAME: offline image operations and generated experimental inputs
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_reagent.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, recursive experimental access from self-produced inputs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""

from collections import Counter
from itertools import product
import json
import numpy as np
from reagent_bench import catalog
from audit_vantage import ROOT, digest, open_record


def resolve(table, i):
    # Take every action available at the current round simultaneously.
    # The remaining candidates necessarily make the same next inventory.
    candidates = np.arange(len(table))
    stock = {64, 192}
    round_id = 0
    while True:
        keys = [256*x+y for x, y in product(sorted(stock), repeat=2)]
        actual = table[i, keys]
        candidates = candidates[np.all(table[candidates[:, None], keys] == actual, axis=1)]
        if len(candidates) == 1:
            return round_id
        products = set(map(int, actual))
        if products <= stock:
            return -1
        stock.update(products)
        round_id += 1


def analyze(name, survey, panel):
    table, labels = catalog(name)
    assert digest(table.tobytes()) == panel['digest']
    rounds = [resolve(table, i) for i in range(len(labels))]
    assert rounds.count(0) == survey['stock_only']
    common, union = set(range(len(labels))), set()
    for arm, r in survey['arms'].items():
        ids = {i for i, t in enumerate(r['cases']) if t['chain'] >= 2}
        common &= ids
        union |= ids
        for i, t in enumerate(r['cases']):
            if t['solved']:
                assert rounds[i] >= 0
            if rounds[i] >= 0:
                assert t['chain'] <= rounds[i]
    live = survey['arms']['live']['cases']
    print(name, 'first complete resolution at depth (-1 means impossible)', sorted(Counter(rounds).items()))
    print('two-link intersection', sorted(common), 'union', sorted(union))
    print('two-link depths', Counter(rounds[i] for i in union))
    print('extra reachable', sum(d >= 0 and not x['solved'] for d, x in zip(rounds, live)))
    print('solved inside eight calls cold', sum(t['cold_credit'] > 0 for t in live))
    print('solved using a constant preparation', sum(t['solved'] and any(e['constant'] for e in t['events']) for t in live))


if __name__ == '__main__':
    assert __debug__
    ledger = json.loads((ROOT/'reagent_ledger.json').read_bytes())
    raw = (ROOT/'reagent.holo').read_bytes()
    for name, panel in open_record(raw, digest(raw), 'compass.reagent.v1').items():
        analyze(name, ledger[name], panel)
