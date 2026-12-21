"""Describe only the question paths already observed in completed 027 strata.

FRAME: readout
OFF-FRAME: diagnosing an anonymous measurement on a finite dispatcher
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B strategy_stop.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learning question choice from terminal feedback on unrelated tables
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim
"""
from collections import Counter
import json
from audit_strategy import ROOT, digest
from strategy_service import menus, offer


def count():
    masks = menus()[-1]
    path = ROOT/'strategy_prefix.jsonl'
    assert digest(path.read_bytes()) == '2719291af5ae1a88f3a44238be9b20745f16b2a55b71affdf9bc879ffb7cbeb2'
    counts = {'unit': Counter(), 'metered': Counter()}
    with path.open() as f:
        for line in f:
            key, tariff, fit, j, rows = json.loads(line)
            if 'layer5' in key:
                break
            if j % 15 == 0:
                menu = offer(int(key.split('_')[-1]), fit, j//15, masks, tariff)
            s = counts[tariff]
            available = set(range(26))
            remaining = menu['table']
            cash, fee = menu['budget'], menu['fees']
            for a, b in rows['live']['path']:
                legal = [u for u in available if fee[u] <= cash]
                splits = {}
                for u in legal:
                    n = sum(row[u] for row in remaining)
                    splits[u] = min(n, len(remaining)-n)
                best = max(splits.values())
                s['n'] += 1
                s['balanced'] += splits[a] == best
                s['uninformative'] += splits[a] == 0
                s['missed_information'] += splits[a] == 0 and best > 0
                s['strict_saving'] += fee[a] < min(fee[u] for u in legal if splits[u] == best)
                remaining = [row for row in remaining if row[a] == b]
                cash -= fee[a]
                available.remove(a)
    print(counts)


if __name__ == '__main__':
    count()
