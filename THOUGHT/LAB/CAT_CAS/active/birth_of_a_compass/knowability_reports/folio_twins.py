"""Post-run counterfactual decisions. No fitting or scored reruns.

FRAME: readout
OFF-FRAME: pure conditional cells with complete read traces
CARRIER: catalytic_tape
REPRO: python3 -B folio_twins.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, turning local observations into executable experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
"""
from collections import Counter
import json
from pathlib import Path
from random import Random
from time import process_time

from folio import request, install
from folio_check import transcript


def inspect():
    assert __debug__
    start = process_time()
    total, stats = Counter(), Counter()
    memory = {}
    records = Path(__file__).with_name('folio_stream.jsonl').read_bytes().splitlines()
    longest = []
    for line in records:
        e = json.loads(line)
        if e['index'] == 0:
            rng = Random(int(e['label'][-7:])+99)
        s = e['sheet']
        n,w,m = s['n'],s['wiring'],s['machine']
        qs = e['live']['trials']
        paths = {}
        seen = {}
        for i,q in enumerate(qs):
            actual = request(n,w,memory,'live',rng,stats)
            assert actual == {k:v for k,v in q.items() if k!='response'}
            for step,parent,leaf,child,fresh in e['causal']['links']:
                if step != i+1:
                    continue
                assert leaf not in memory
                if (i,leaf) not in seen:
                    alias = memory.copy()
                    # Earlier paid paths never reached this terminal.
                    events,reply = transcript(n,w,m,q['mask'],leaf)
                    assert leaf in events and reply != q['response']
                    install(alias,n,w,q['mask'],reply)
                    twin = Random(0)
                    twin.setstate(rng.getstate())
                    other = request(n,w,alias,'live',twin,stats)
                    events = set()
                    if other is not None:
                        events,resp = transcript(n,w,m,other['mask'],leaf)
                        assert set(other['targets']) <= events - alias.keys()
                    seen[i,leaf] = (alias,other,events)
                    total['worlds'] += 1
                alias,other,events = seen[i,leaf]
                total['edges'] += 1
                if child in alias:
                    total['already_observed'] += 1
                elif child in events:
                    total['recovered'] += 1
                else:
                    total['delayed_or_absent'] += 1
                if other is None or other['mask'] != qs[step]['mask']:
                    total['changed_input_or_stop'] += 1
                if other is None:
                    total['stopped'] += 1
                elif child in other['targets']:
                    total['targeted_again'] += 1
                if (fresh and other is not None and child not in alias and
                        child not in events and other['mask'] != qs[step]['mask']):
                    total['fresh_changed_missed'] += 1
                    path = paths.get((i,parent),[])+[[step,parent,leaf,child]]
                    if len(path)>len(paths.get((step,child),[])):
                        paths[step,child] = path
                    if len(path)>len(longest):
                        longest = path
                        example = (e['label'],e['index'])
            install(memory,n,w,q['mask'],q['response'])
        assert memory == e['live']['program']
    print(dict(total))
    print('longest fresh delayed with new input',longest,example if longest else None)
    print('diagnostic CPU',process_time()-start,dict(stats))


if __name__ == '__main__':
    inspect()
