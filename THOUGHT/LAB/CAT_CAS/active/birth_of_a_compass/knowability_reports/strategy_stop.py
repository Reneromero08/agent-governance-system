"""Reconstruct only the spent prefix of 027, through the first failed physical check.

FRAME: readout
OFF-FRAME: diagnosing an anonymous measurement on a finite dispatcher
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B strategy_stop.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learning question choice from terminal feedback on unrelated tables
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim
"""
import json
import sys
from time import process_time
from collections import Counter
import torch

from audit_strategy import (plans, ROOT, KIND, CAP, GATE, open_record, digest, Ledger,
                            pack, seal, evaluate, learn)
from strategy_service import menus, offer, ARMS, transfer, device, Bench
from verify_strategy import Chooser, truth, scoring, replay, read

ORIGINAL = [
    [600, 600, 180, 170, 231, 225, 600, 600, 600],
    [491, 491, 139, 117, 229, 122, 262, 468, 467],
    [600, 600, 166, 170, 235, 207, 600, 600, 600],
    [479, 479, 113, 112, 221, 129, 248, 473, 473]]
SEEDS = [[120]*5, [86, 101, 99, 102, 103], [120]*5, [100, 97, 103, 78, 101]]


def check_fit(cfg):
    path = ROOT/'strategy_training.json'
    assert digest(path.read_bytes()) == 'b870bc50c62bef667965845c41c27e31e8cb20590a8547defea741443bab47a7'
    log = read(path.name)
    assert log['pin'] == '02b8cefb177cf83335e9a3b6a9e6bbee15415ba6d37772fbd3c5ca7f56571694'
    weights = open_record((ROOT/'protocol_strategy.holo').read_bytes(), log['pin'], KIND)['fits']
    assert [f['seed'] for f in weights] == cfg['seeds']
    assert len(log['batches']) == len(weights)
    for batch in log['batches']:
        assert len(batch) == cfg['updates']
        for live, actual, assigned, a, b in batch:
            assert len(live) == len(actual) == len(assigned) == cfg['batch']
            assert assigned == live[-1]+live[:-1] and len(a) == len(b) == 64
        assert batch[0][3] == batch[0][4] and batch[0][0] == batch[0][1]
    return weights


def certify_fault(slot, parent, words, tables, actions):
    actual, secret = truth('layer5', 515513, 79, json.dumps(slot), tuple(words))
    expected = tables[4]
    assert [i for i in range(8) if actual[i] != expected[i]] == [3]
    assert all(w == 0 for w, _, _ in actions)
    assert expected[3][1] != expected[3][2] and actual[3][1] == actual[3][2]
    rack = device('layer5', 515513, 79, slot)
    b = Bench(rack, parent)
    assert b.bound and tuple(tuple(b.table(w)) for w in words) == actual
    from protocol_service import inverse, spectrum
    cycles = []
    for bit in (0, 1):
        for x, y in rack.bank[0]:
            ops = dict(X=x, Y=y, x=inverse(x), y=inverse(y))
            seq = range(len(x))
            for letter in rack.w.swapcase() if bit else rack.w:
                seq = [ops[letter][i] for i in seq]
            sizes = spectrum(seq)
            assert all(n % 2 for n in sizes) and sizes == spectrum([seq[i] for i in seq])
            cycles.append(sizes)
        assert rack.value(0, 2, bit) == rack.value(0, 1, bit) == rack.value(1, 1, bit)
    return dict(seed=515513, index=79, word=words[3], expected=expected[3],
                observed=actual[3], cycle_lengths=cycles)


def prefix(cfg, price, fits, service):
    ledger, completed = Ledger(), []
    for key in price['holdouts'][:2]:
        for tariff in ('unit', 'metered'):
            stats, _ = evaluate(key, tariff, fits, price, cfg, service, ledger)
            i = len(completed)
            assert [stats['total'][a] for a in ARMS] == ORIGINAL[i]
            assert stats['wins']['live'] == SEEDS[i]
            completed.append(dict(key=key, schedule=tariff, **stats))
    # Guard against ever issuing an unspent call, even if the old assertion changes.
    import strategy_service
    def guarded(kind, seed, j, slot):
        if (kind, seed) != ('layer5', 515513) or j > 79:
            raise ValueError('outside spent prefix')
        return device(kind, seed, j, slot)
    strategy_service.device = guarded
    try:
        transfer(price['holdouts'][2], 'unit', fits[:1], service, ledger)
    except AssertionError as exc:
        import traceback
        assert 'assert grade.bound' in traceback.extract_tb(exc.__traceback__)[-1].line
    else:
        raise ValueError('expected physical stop')
    finally:
        strategy_service.device = device
    assert ledger.data.count(b'\n') == 2479
    return completed, ledger.data


@torch.no_grad()
def audit(data, fits, service, completed):
    words, actions, slot, _, tables, masks = service
    models = []
    for weights in fits:
        group = {}
        for a in ('initial', 'live', 'yoked'):
            net = Chooser().double()
            net.load_state_dict({k: torch.tensor(v, dtype=torch.float64)
                                 for k, v in weights[a].items()})
            group[a] = net
        models.append(group)
    wins = [{a: [0]*5 for a in ARMS} for _ in completed]
    paths = [Counter() for _ in completed]
    for i, line in enumerate(data.splitlines()):
        key, tariff, f, j, rows = json.loads(line)
        _, kind, seed = key.split('_')
        if j % 15 == 0:
            menu = offer(int(seed), f, j//15, masks, tariff)
            logits = scoring(models[f], menu)
        real, secret = truth(kind, int(seed), j, json.dumps(slot), tuple(words))
        assert real == tables[j % 15] and rows['live'] == rows['rename']
        for a in ARMS:
            hit = replay(rows[a], a, menu, tables, real, secret, actions, words, logits)
            if i < 2400:
                wins[i//600][a][f] += hit
        if i < 2400:
            paths[i//600].update({a: int(rows['live']['path'] == rows[a]['path'])
                                  for a in ('balance', 'ratio', 'cheap')})
    for k, stats in enumerate(completed):
        assert wins[k] == stats['wins']
        stats['identical_live_paths'] = paths[k]


def main(record):
    assert __debug__
    start = process_time()
    price, cfg = plans()
    fits = check_fit(cfg)
    if not record:
        assert learn(cfg, False) == fits
    torch.set_num_threads(1)
    service = menus()
    words, actions, slot, parent, tables, _ = service
    fault = certify_fault(slot, parent, words, tables, actions)
    completed, data = prefix(cfg, price, fits, service)
    audit(data, fits, service, completed)
    seal('strategy_prefix.jsonl', bytes(data), record)
    receipt = dict(plan=digest(GATE.read_bytes()), capability_plan=digest(CAP.read_bytes()),
                   status='stopped-unscored', completed=completed, fault=fault,
                   source='deterministic reconstruction of pre-stop traces, four totals matched stdout')
    seal('strategy_stop.json', pack(receipt), record)
    print('verified through mismatch only, parent CPU', process_time()-start)


if __name__ == '__main__':
    assert sys.argv[1:] in (['record'], ['check'])
    main(sys.argv[1] == 'record')
