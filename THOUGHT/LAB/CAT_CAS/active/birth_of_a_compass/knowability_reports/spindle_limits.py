"""Post-score check from raw replies. Analytical controls never enter the learner.

FRAME: readout
OFF-FRAME: reconstruction diagnostic on anonymous parser configurations
CARRIER: catalytic_tape
REPRO: python3 -B audit_spindle.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, testing learning which experiments to compose
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim
"""
from itertools import combinations
import json
from math import factorial,prod
from pathlib import Path
import textwrap

from audit_spindle import serve
from spindle import ALPHABET

ROOT = Path(__file__).resolve().parent


def check(f,row):
    common = None
    for mode,arm in row['arms'].items():
        refs = row['refs'][::(-1 if mode=='reverse' else 1)]
        programs = arm['programs']
        words = [p['word'] for p in programs]
        columns = arm['replies']
        outputs = arm['outputs']
        signatures = {r:tuple(col[j] for col in columns) for j,r in enumerate(refs)}
        for r,sig in signatures.items():
            for w,k in zip(words,sig):
                assert outputs[k].encode()==serve(f,r,w)
        missed = {(r,s) for r,s in combinations(range(16),2) if signatures[r]==signatures[s]}
        common = missed if common is None else common & missed
        classes = [list(signatures.values()).count(v) for v in set(signatures.values())]
        count = prod(factorial(n) for n in classes)
        total = 16*sum(16+len(w) for w in words)
        for rack,trace in zip(row['racks'],arm['traces'],strict=True):
            # One representative for every full equivalence class must survive.
            possible = [set(refs) for _ in refs]
            for i,j in trace:
                total += 16+len(words[j])
                possible[i] = {r for r in possible[i] if signatures[r][j]==signatures[rack[i]][j]}
            # Check all final ambiguity classes independently on the known true matching.
            for i,r in enumerate(rack):
                group = {x for x in refs if signatures[x]==signatures[r]}
                assert group<=possible[i]
            reach = [{j for j,x in enumerate(rack) if x in choices} for choices in possible]
            for k in range(16):
                for i in range(16):
                    if k in reach[i]:
                        reach[i] |= reach[k]
            for i,j in combinations(range(16),2):
                assert (j in reach[i] and i in reach[j])==(signatures[rack[i]]==signatures[rack[j]])
            total += 4096*(count>1)
        assert arm['stats']['bill']==total
        if mode=='live':
            print(row['name'],'class sizes',sorted(classes),'maps per rack',count,'missed',sorted(missed))
    print('common across arms',sorted(common))
    return common


def limits():
    rows = list(map(json.loads,(ROOT/'spindle_stream.jsonl').read_text().splitlines()))
    csv_missing,no_missing,wrapped = [check(i,row) for i,row in enumerate(rows)]
    assert not no_missing
    # Relabeling quote marks commutes with toggling quotechar and relabeling fields.
    # Use the entire paid library to check both the transformation and its limit.
    exchange = str.maketrans("'\"", "\"'")
    active = rows[0]['arms']['live']
    programs = active['programs']
    for p in programs:
        w = p['word']
        for r in range(16):
            tag,values = json.loads(serve(0,r,w))
            assert tag=='ok'
            renamed = [[field.translate(exchange) for field in line] for line in values]
            assert json.loads(serve(0,r^4,w.translate(exchange)))==['ok',renamed]
    assert programs[62]['edit'][1]==13
    assert csv_missing=={(r,r+1) for r in (0,2,8,10)}
    for k in (13,62):
        w = programs[k]['word']
        twin = w.translate(exchange)
        print(k,repr(w),'analyst reflection',repr(twin),
              sorted((r,s) for r,s in csv_missing if serve(0,r,twin)!=serve(0,s,twin)))
    witnesses = [programs[i]['word'] for i in (3,5,7,13,62)]
    witnesses += [w.translate(exchange) for w in witnesses[-2:]]
    assert len({tuple(serve(0,r,w) for w in witnesses) for r in range(16)})==16
    print('seven-word CSV witness verified')
    assert wrapped=={(r,r^2) for r in range(16) if not r&2}
    # Tabs expand to spaces. Every other emitted character is a translation fixed point.
    wrapper = textwrap.TextWrapper()
    assert wrapper.expand_tabs and '\n' not in ALPHABET
    emitted = set(ALPHABET)-{'\t'} | {' '}
    assert all(c.translate(wrapper.unicode_whitespace_trans)==c for c in emitted)
    assert all(serve(2,r,'a\nb')!=serve(2,s,'a\nb') for r,s in wrapped)
    print('one extra newline separates',len(wrapped),'pairs outside the supplied alphabet')


if __name__=='__main__':
    assert __debug__
    limits()
