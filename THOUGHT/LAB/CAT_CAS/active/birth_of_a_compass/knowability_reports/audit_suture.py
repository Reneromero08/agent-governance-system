"""Measure first mismatches on actual JSON and XML before replaying every route.

FRAME: readout
OFF-FRAME: anonymous streaming syntax repair on two software parsers
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_suture.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, use corrections as experiments behind an earlier failure
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software syntax channels, no hardware claim
"""
import json
from itertools import product
from resource import getrusage, RUSAGE_SELF
import sys
from time import monotonic, process_time
from xml.parsers import expat
from audit_graft import ROOT, digest, envelope, transition, open_record, pack, seal
from geometry import move
from suture import Bench, mismatch, grow
from suture_verify import verify

PLAN = ROOT.parents[3]/'_research/gates/compass-counterfactual/064.plan.json'
PIN = 'b41b1bb397c05d9affd83e08baf147cba273d84224b81d377a36a8f20b797b60'
KIND = 'compass.suture.v1'
ARMS = ['live', 'address', 'bisect', 'blind', 'modal']


def parse(n, word, guess):
    if n == 5:
        pre = ''.join(('[', '{"v":')[b] for b in reversed(word))+'0'
        text = pre+''.join(']}'[b] for b in guess)
        try:
            json.loads(text)
        except json.JSONDecodeError as error:
            return error.pos-len(pre)
    else:
        parser = expat.ParserCreate()
        parser.Parse(''.join(('<a>', '<b>')[b] for b in reversed(word))+'0', False)
        for i, b in enumerate(guess):
            try:
                parser.Parse(('</a>', '</b>')[b], i == n-1)
            except expat.ExpatError:
                return i
    return n


def native(n):
    words = tuple(product(range(2), repeat=n))
    pairs = list(product(words, repeat=2))
    packet = bytes(parse(n, w, y) for w, y in pairs)
    answers, receipt = move(packet)
    assert receipt['restored'] and answers == packet
    errors = dict(zip(pairs, answers, strict=True))
    for (w, y), j in errors.items():
        assert mismatch(w, y) == j
        for i in range(j):
            wrong = y[:i]+(1-y[i],)+y[i+1:]
            assert errors[w, wrong] == i
    return errors


def study(n):
    start = monotonic()
    bench = Bench(n, native(n))
    raw, stats, timing = {}, {}, {}
    print(n, 'native and table seconds', monotonic()-start)
    for mode in ARMS:
        t = monotonic()
        raw[mode] = grow(bench, mode)
        timing[mode] = round(monotonic()-t, 4)
    for mode in ARMS:
        stats[mode] = verify(bench, mode, raw[mode])
        print(mode, timing[mode], stats[mode], flush=True)
    best = min(ARMS[1:], key=lambda k: stats[k]['calls'])
    def score(key):
        s = stats[key]
        return dict(value=10000*s['calls']/stats[best]['calls'],
                    costs=dict(routes=len(bench.routes), max_calls=s['worst'],
                               deployments=s['deployed']))
    row = dict(candidate=score('live'), baseline=score(best), signal=stats['live']['chains'],
               noise=0, valid=True, uncertainty=0)
    return raw, dict(stats=stats, best=best, native=len(bench.errors),
                     routed=len(bench.routing)*len(bench.routes)), row


def main(mode):
    assert __debug__ and mode in ('record', 'check') and digest(PLAN.read_bytes()) == PIN
    start = monotonic()
    raw, ledger, rows = {}, {}, {}
    for key, n in zip(json.loads(PLAN.read_bytes())['holdouts'], (5, 6), strict=True):
        raw[key], ledger[key], rows[key] = study(n)
    payload = json.loads(pack(dict(plan=PIN, trees=raw)))
    packet = envelope(KIND, payload, [transition({}, payload, 'project', 0)], 'all histories')
    assert open_record(packet, digest(packet), KIND) == payload
    seal('suture.holo', packet, mode == 'record')
    seal('suture_ledger.json', pack(ledger)+b'\n', mode == 'record')
    seal('suture_pairs.json', pack(dict(plan_sha256=PIN, trials=['suture'], rows=rows))+b'\n',
         mode == 'record')
    print('wall', monotonic()-start, 'cpu', process_time(), 'RSS KiB', getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    main(sys.argv[1])
