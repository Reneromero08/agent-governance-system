"""Recheck the bounded search and replay any claimed links without the large search.

FRAME: readout
OFF-FRAME: residual order of archived byte streams under local composition
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error linotype_witness.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, generate the next observable by operating on the traces
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous software measurement, no hardware claim
"""
import json
import sys
from collections import Counter
from time import monotonic

from audit_linotype import ROOT,seal,read,blocks,open_record,KIND,pack,digest
from linotype import choose,update,reset
from linotype_proof import verify,scan,apply,price

PACKET = '6116c4398e8de0d289cdaa693496f7a1084d1a2e4e250db642cd8f097dc0d152'


def program(table,fit,start,*,observations=None):
    # Select the coloring in the hypothetical history, then transplant it
    # to the eligible edges of the original archive.
    left = set(choose(table if observations is None else observations,fit,'live'))
    pairs = sorted((x,y) for x,y in table if x in left and y!=-1 and y not in left)
    return dict(enumerate(pairs,start))


def gram(seq,k):
    out = Counter()
    for row in seq:
        s = bytes(row)
        out.update(s[j:j+k] for j in range(len(s)-k+1))
        out['left',s[:k-1]] += 1
        out['right',s[65-k:]] += 1
    return out


def inspect(raw,log,path):
    if not path:
        return []
    trace = []
    old = raw
    states = []
    fit = reset()
    start = 256
    for j in range(4):
        table = scan(old)
        rules = program(table,fit,start)
        new = apply(old,rules)
        nxt = scan(new)
        assert read(nxt)[1]==log['tables'][j+1]
        start += len(rules)
        states.append((fit,table,rules,start,nxt))
        fit = update(fit,table,rules,nxt)
        old = new
    grant,prior = None,None
    for n,entry in enumerate(path):
        step = entry['step']
        assert step==path[0]['step']+n and 1<=step<=4
        i = step-1
        fit,table,rules,start,actual = states[i]
        offset,a,b = entry['swap']
        width = 2**step
        assert 0<=a<b<64 and width-1<=offset<64
        assert raw[a][offset-width+1:offset]==raw[b][offset-width+1:offset]
        changed = raw.copy()
        changed[a] = raw[a][:offset]+raw[b][offset:]
        changed[b] = raw[b][:offset]+raw[a][offset:]
        assert gram(raw,width)==gram(changed,width)
        normal = raw
        for s,info in enumerate(states[:i]):
            assert scan(normal)==scan(changed)==info[1]
            normal,changed = apply(normal,info[2]),apply(changed,info[2])
        assert scan(normal)==scan(changed)==table
        if grant is not None:
            assert rules!=grant and scan(apply(changed,grant))==scan(apply(normal,grant))
        rival = scan(apply(changed,rules))
        assert scan(apply(normal,rules))==actual!=rival
        cell = tuple(entry['cell'])
        assert [actual[cell],rival[cell]]==entry['hits'] and actual[cell]!=rival[cell]
        assert [price(actual)[0],price(rival)[0]]==entry['bits']
        cells = {k for k in actual.keys()|rival.keys() if actual[k]!=rival[k]}
        fresh = {x for k in cells for x in k if x in rules}
        previous = states[i-1][2] if i else {}
        assert any(x in rules and (not i or set(rules[x])&previous.keys()) for x in cell)
        # Trace provenance without using it to choose witnesses.
        parents = {y for x in fresh for y in rules[x] if y in previous}
        row = dict(step=step,window=width,new_symbols=sorted(fresh),
                   changed_cells=len(cells),parents=sorted(parents))
        if prior is not None:
            row['direct_overlap'] = sorted(parents&prior)
        if n+1<len(path):
            grant = program(actual,update(fit,table,rules,rival),start,observations=rival)
            chosen = states[i+1][2]
            assert len(set(grant.values())^set(chosen.values()))==entry['changed_rules']
        prior = fresh
        trace.append(row)
    return trace


def main(mode):
    assert __debug__ and mode in ('check','record')
    start = monotonic()
    saved = open_record((ROOT/'linotype.holo').read_bytes(),PACKET,KIND)
    prior = json.loads((ROOT/'linotype_ledger.json').read_bytes())
    blob = (ROOT/'linotype_links.json').read_bytes()
    links = json.loads(blob)
    result = dict(source=digest(blob))
    seen = set()
    for k,ext in [('splice-python',b'.py'),('splice-lean',b'.lean')]:
        rows = []
        for (tag,raw),log,case,orig in zip(blocks(ext,seen),saved[k],links[k],prior[k],strict=True):
            assert tag==log['source']
            limited = verify(raw,'live',log['live'],lambda t:read(t)[1])
            assert limited['depth']==len(case['early'])
            for name in ('counts','bits','types','symbols','volume'):
                assert limited[name]==orig['live'][name]
            rows.append(dict(limited=inspect(raw,log['live'],case['early']),
                             full=inspect(raw,log['live'],case['path'])))
        result[k] = rows
        print(k,Counter(len(r['limited']) for r in rows),Counter(len(r['full']) for r in rows))
    seal('linotype_witness.json',pack(result)+b'\n',mode=='record')
    print('wall',monotonic()-start)


if __name__=='__main__':
    main(sys.argv[1])
