"""Regrade the frozen 206–208 forecasts using only local Git objects.
Run from the Lab root with Python 3.10+. This does not verify blind access.
"""
if not __debug__:
    raise SystemExit("Run without -O; this replay uses assertions.")
from collections import Counter
from decimal import Decimal as D
from fractions import Fraction as F
import json, subprocess
path='THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/automorphic_instruments/one_digit/'
cohort='c4bbf211bf7e4d1b82d2a6158d5a8aa2f1a4d00c'
forecast='36c0adb21efe0f83fc11b68b87829ac1643c2965'
grade='ad1a211e55ce29372968f45bd2f95e3ecd82b4bd'
def git(*args): return subprocess.check_output(['git',*args])
def read(commit,name): return json.loads(git('show',commit+':'+path+'t206_'+name+'.json'),parse_float=D)
git('merge-base','--is-ancestor',cohort,forecast)
git('merge-base','--is-ancestor',forecast,grade)
co=read(cohort,'eleven')
forms=read(cohort,'catalogue')['forms']
primes=co['primes']
ids={tuple(round(form['first'][p-1]*10**6) for p in primes):form['index'] for form in forms}
packets=list(map(tuple,co['packets']))
assert len(ids)==len(packets)==len(set(packets))==33 and set(packets)==set(ids)
order=[ids[x] for x in packets]
assert len(set(order))==33
pred=read(forecast,'predictions')
refs=read(grade,'grids')['rows']
def match(rows):
    if Counter(row['index'] for row in rows)!=Counter(order):
        raise ValueError('case inventory mismatch')
    return {row['index']:row for row in rows}
r=match(refs)
for bad in (refs[1:],refs[1:]+refs[1:2],refs[1:]+[dict(refs[0],index='unexpected')]):
    try: match(bad)
    except ValueError: pass
    else: raise ValueError('negative inventory control unexpectedly passed')
assert len(pred['details'])==len(pred['rows']['fixed'])==len(order)
assert list(map(str,pred['targets'][-2:]))==['67','71']
for side in ('first','second','project'):
    stats={}
    for i, detail, verdict in zip(order,pred['details'],pred['rows']['fixed'],strict=True):
        assert not verdict['abstained'] and detail['estimates'] is not None
        v=detail['estimates']
        ref=r[i][side]
        if side!='project': ref=ref['primes']
        for key,value,target,tol in [('67 early',v['first']['difference'],'67','0.10'),
              ('67 corrected',v['second']['corrected'],'67','0.001'),
              ('67 midpoint',v['second']['intervals']['primary']['midpoint'],'67','0.001'),
              ('67 joint',v['ten']['raw'][8],'67','0.001'),
              ('71 difference',v['second']['hidden71'],'71','0.10'),
              ('71 joint',v['ten']['raw'][9],'71','0.10')]:
            misses=stats.setdefault(key,[])
            if value is None or abs(F(value)-F(ref[target]))>F(tol): misses.append(i)
    for key,misses in stats.items(): print(side,key,f'{len(order)-len(misses)}/{len(order)}','misses',misses)
    assert len(stats['67 early'])==8 and all(not stats[key] for key in ('67 corrected','67 midpoint','67 joint'))
    assert len(stats['71 difference'])==len(stats['71 joint'])==2
print('PASS missing, same-count duplicate, and same-count unexpected case rejected')
