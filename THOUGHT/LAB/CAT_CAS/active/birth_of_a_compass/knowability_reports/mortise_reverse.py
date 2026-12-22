"""Cross-check the published shared program using a backwards byte interpreter.

FRAME: readout
OFF-FRAME: exact access under deletion of previously discovered relations
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error mortise_reverse.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, test necessity of an observed relation after recompilation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous software measurement, no hardware claim
"""
from audit_linotype import ROOT,blocks
from collections import Counter
import json
import sys

assert __debug__ and sys.argv[1:]==['check']

p=json.loads((ROOT/'mortise_shared.json').read_bytes())
bs={bytes.fromhex(h) for h in p['ban']}
def f(row,t):
    result=[]
    L=lambda x:(len(x)==1 and (x[0]&8 if t==1 else x[0] in (32,41,61,98,113)))
    i=len(row)
    while i:
        if i>1 and L(row[i-2]) and not L(row[i-1]) and not any(b in row[i-2]+row[i-1] for b in bs):
            result.append(row[i-2]+row[i-1])
            i-=2
        else:
            result.append(row[i-1])
            i-=1
    return result[::-1]
def run(bank):
    rows=[[bytes([x]) for x in row] for row in bank]
    for i in [1,2]:
        rows=[f(r,i) for r in rows]
        yield Counter((x,y) for r in rows for x,y in zip([b'']+r,r+[b'']))
seen=set()
src={k:blocks(e,seen) for k,e in [('splice-python',b'.py'),('splice-lean',b'.lean')]}
cases=set()
def expand(z):
    if z<256:
        return bytes([z])
    if z<65792:
        return bytes(divmod(z-256,256))
    a,b=divmod(z-65792,65792)
    return expand(a)+expand(b)
for q,h in zip(json.loads((ROOT/'mortise_spans.json').read_bytes()),p['hits']):
    key=(q['group'],q['index'],tuple(q['target']))

    cases.add(key)
    a=src[key[0]][key[1]][1]
    b=a.copy()
    k,i,j=key[2]
    b[i],b[j]=a[i][:k]+a[j][k:],a[j][:k]+a[i][k:]
    u,v=run(a)
    s,t=run(b)
    assert u==s and v!=t
    cell=tuple(map(expand,h['cell']))
    print(key,cell,v[cell],t[cell],h['counts'])
    assert [v[cell],t[cell]]==h['counts']
assert len(cases)==5
print(len(cases),'distinct targets verified')
