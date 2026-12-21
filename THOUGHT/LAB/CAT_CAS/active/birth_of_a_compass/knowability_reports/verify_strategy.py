"""Reconstruct physical partitions and verify trained scores with independent tensor inference.

FRAME: readout
OFF-FRAME: diagnosing an anonymous measurement on a finite dispatcher
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_strategy.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learning question choice from terminal feedback on unrelated tables
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim
"""
from collections import Counter
from functools import lru_cache
import json
from time import process_time
import torch

from audit_strategy import plans, CAP, GATE, ROOT, open_record, KIND, digest
from strategy_service import menus, offer, ARMS, CONTROLS, RIVALS
from terminal_strategy import Chooser
from verify_closure import instrument, read


@lru_cache(None)
def truth(kind, seed, j, slot_bytes, words):
    partition, secret, _ = instrument(kind, seed, j, json.loads(slot_bytes))
    tables = tuple(tuple(next(min(c) for c in partition(w) if i in c)
                         for i in range(16)) for w in words)
    return tables, secret


def scoring(models, menu):
    x = torch.tensor(menu['table'], dtype=torch.float64)[None]
    prepared = {a: model.embed(x) for a, model in models.items()}
    fees = torch.tensor(menu['fees'], dtype=torch.float64)[None]

    @lru_cache(None)
    def logits(name, mask, budget):
        keep = torch.tensor(mask, dtype=torch.bool)[None]
        credit = torch.tensor([budget], dtype=torch.float64)
        score = models[name](prepared[name], keep, fees, credit)
        return score[0].numpy().round(8).tolist()
    return logits


def replay(entry, arm, menu, tables, real, secret, actions, words, logits):
    n = len(entry['p'])
    assert sorted(entry['p']) == [[i, k, 1+int(k == addr)]
            for i, addr in enumerate(secret) for k in range(addr+1)]
    keep = (True,)*15
    remaining, spent = set(range(26)), 0
    members, letters = 8*n, n
    for k, bit in entry['path']:
        funds = menu['budget'] - spent
        available = sorted(j for j in remaining if menu['fees'][j] <= funds)
        assert sum(keep) > 1 and k in available
        if arm not in RIVALS:
            if arm == 'random':
                assert k == available[0]
            else:
                name = arm if arm in ('initial', 'yoked') else 'live'
                score = logits(name, (True,)*15 if arm == 'blocked' else keep, funds)
                assert k == max(available, key=score.__getitem__)
        remaining.remove(k)
        spent += menu['fees'][k]
        w, left, right = actions[menu['order'][k]]
        members += 4*len(left)
        letters += len(words[w])
        def reply(t):
            return int(sorted(t[w][x] for x in left) != sorted(t[w][x] for x in right))
        assert bit == reply(real) ^ menu['polarity'][k]
        keep = tuple(alive and reply(tables[j]) == reply(real)
                     for j, alive in zip(menu['rows'], keep))
    assert any(keep)
    if sum(keep) == 1:
        assert entry['result'] == list(real[0])
    else:
        assert entry['result'] is None
        if arm not in RIVALS:
            assert all(menu['fees'][j]+spent > menu['budget'] for j in remaining)
    assert entry['bill']['members'] == members and entry['bill']['raw_letters'] == 6*letters
    assert entry['bill']['calls'] == n+len(entry['path']) and entry['bill']['credits'] == spent
    return int(sum(keep) == 1)


@torch.no_grad()
def verify():
    assert __debug__
    start = process_time()
    torch.set_num_threads(1)
    price, cfg = plans()
    log = read('strategy_training.json')
    weights = open_record((ROOT/'protocol_strategy.holo').read_bytes(), log['pin'], KIND)['fits']
    assert [fit['seed'] for fit in weights] == cfg['seeds']
    assert len(log['batches']) == len(weights)
    runs = []
    for fit, batches in zip(weights, log['batches']):
        assert len(batches) == cfg['updates']
        for success, actual, assigned, live, control in batches:
            assert len(success) == len(actual) == len(assigned) == cfg['batch']
            assert assigned == success[-1]+success[:-1]
            assert len(live) == len(control) == 64
        assert batches[0][3] == batches[0][4] and batches[0][0] == batches[0][1]
        models = {}
        for name in ('initial', 'live', 'yoked'):
            model = Chooser().double()
            model.load_state_dict({k: torch.tensor(v, dtype=torch.float64) for k, v in fit[name].items()})
            models[name] = model
        runs.append(models)
    words, actions, slot, parent, tables, masks = menus()
    report = read('strategy_capability.result.json')
    prices = read('strategy_pairs.json')
    assert report['plan_sha256'] == digest(CAP.read_bytes())
    assert prices['plan_sha256'] == digest(GATE.read_bytes())
    with (ROOT/'strategy_stream.jsonl').open() as stream:
        for key in price['holdouts']:
            _, kind, num = key.split('_')
            for tariff in ('unit', 'metered'):
                stats = report['strata'][key][tariff]
                wins = {a: [0]*len(runs) for a in ARMS}
                totals = {a: Counter() for a in ARMS}
                for f, models in enumerate(runs):
                    for j in range(120):
                        if j % 15 == 0:
                            menu = offer(int(num), f, j//15, masks, tariff)
                            logits = scoring(models, menu)
                        k, mode, fit, index, rows = json.loads(next(stream))
                        assert (k, mode, fit, index) == (key, tariff, f, j)
                        real, secret = truth(kind, int(num), j, json.dumps(slot), tuple(words))
                        assert real == tables[j % 15] and rows['live'] == rows['rename']
                        for a in ARMS:
                            wins[a][f] += replay(rows[a], a, menu, tables, real, secret, actions,
                                                 words, logits)
                            totals[a].update(rows[a]['bill'])
                assert wins == stats['wins']
                for a, bill in totals.items():
                    assert all(stats['bills'][a][k] == v for k, v in bill.items())
                if tariff == 'metered':
                    row = prices['rows'][key]
                    assert row['candidate']['value'] == sum(wins['live'])
                    assert row['baseline']['value'] == max(sum(wins[a]) for a in RIVALS)
                    assert row['signal'] == sum(wins['live'])-max(sum(wins[a]) for a in CONTROLS)
                print(key, tariff, 'verified', wins['live'])
        assert next(stream, None) is None
    print('verification CPU', process_time()-start)


if __name__ == '__main__':
    verify()
