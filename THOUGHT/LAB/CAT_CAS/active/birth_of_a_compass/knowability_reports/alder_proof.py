"""Check optimizer response bounds and old-interface nullspaces independently.

FRAME: readout
OFF-FRAME: isolated Eigen Buddy low rank phase adapters with controlled input columns
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error alder_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, distinguish access from scheduling and derive the entire observable space
BRANCH_STATUS: OPEN
OFF_MOONSHOT: diagnostic training on software copies, no model deployment or quality claim
"""
import base64
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
import json
import zlib
import numpy as np
from sympy import Matrix
from climb_proof import ROOT, extract_locked_skeleton, verify_repair_preserves_lock, certify_lean_source


def proof():
    src = (ROOT/'Alder.lean').read_text()
    frozen,key = extract_locked_skeleton(src)
    assert key=='a58638d4c0cb6de474f110323037e6874d9edc001e61771a1c55be24bb9d34fc'
    assert frozen.count('<PROOF_SLOT:')==7
    bad = src.replace('1-x*y','1+x*y')
    assert bad!=src and not verify_repair_preserves_lock(frozen,bad)[0]
    result = certify_lean_source(src,original_locked_source=frozen)
    assert result.passed and result.status=='lean_kernel_verified'
    assert result.compiler_output.count("'Alder.")==7 and 'sorry' not in result.compiler_output
    print(result.status,result.certificate_sha256,result.compiler_output)


# Conservative enclosure of 1/sqrt(2*pi) by alternating arctangents.
ONE = 10**22
C = 3989422804014326779399


def constant():
    def atan(n):
        return [sum(F((-1)**i,(2*i+1)*n**(2*i+1)) for i in range(k))
                for k in (20,21)]
    a,b = atan(5)
    c,d = atan(239)
    low,high = 16*a-4*d,16*b-4*c
    assert 2*high*C*C<ONE**2<2*low*(C+1)**2


@lru_cache(None)
def bracket(x):
    # Integrate alternating terms of exp(-t*t/2) from zero.
    a = F(x)
    assert 0<a<3
    total,term = F(0),a
    for i in range(40):
        total += term/(2*i+1)
        term *= -a*a/(2*i+2)
    lower = a*(F(1,2)+C*total/ONE)
    upper = a*(F(1,2)+(C+1)*(total+term/81)/ONE)
    assert 0<upper-lower<F(1,10**20)
    return int(lower*ONE),int(upper*ONE)+1


def certify_rows(X,cmd,rows):
    # W positive integral. Bound the analytic row about the stored doubles.
    bounds = [[bracket(x) for x in z] for z in X]
    error = F(1,10**13)
    for w,row in zip(cmd,rows,strict=True):
        assert all(int(c)==c and c>=0 for c in w)
        for y,h in zip(row,bounds,strict=True):
            u,v = [sum(int(c)*s[i] for c,s in zip(w,h,strict=True)) for i in (0,1)]
            assert F(y)-error<=F(u,u+ONE)<=F(v,v+ONE)<=F(y)+error
    # B is only proposed numerically. All checks below are exact integers.
    k = len(rows)
    scale = 2**56
    A = np.array([[int(x*scale) for x in row] for row in rows],dtype=object)
    B = np.array([[int(x*scale) for x in row]
                  for row in np.linalg.inv(np.array(rows))],dtype=object)
    residual = max(abs(B@A-np.eye(k,dtype=object)*scale**2).sum(axis=1))
    bound = F(residual,scale**2)+F(max(abs(B).sum(axis=1)),scale)*k*(error+F(1,scale))
    assert bound<1
    return float(bound)


def indicators(X,m):
    groups = set()
    for I in combinations(range(len(X[0])),m):
        sets = {}
        for j,row in enumerate(X):
            sets.setdefault(tuple(row[i] for i in I),[]).append(j)
        for g in sets.values():
            groups.add(tuple(g))
    return Matrix([[int(i in g) for i in range(len(X))] for g in sorted(groups)])


def gap(basis,vector):
    # Contrast of max norm 1. Probe activations 3/4 +/- contrast/4.
    v = list(map(F,vector))
    def lower(c):
        x = [F(int(z.p),int(z.q)) for z in c]
        x = [t/max(map(abs,x)) for t in x]
        return (abs(sum(t*y for t,y in zip(x,v,strict=True)))-
                sum(map(abs,x))*F(1,10**13))/2
    return max(map(lower,basis))


def ledger():
    def read(name,pin):
        data = (ROOT/name).read_bytes()
        assert sha256(data).hexdigest()==pin
        return data
    read('alder.holo','03ce4b119b9f225c33633355692a6b761acea6480420bc62e918172394990dd1')
    data = read('alder_calls.jsonl','5c94de0c5cb40d011a0a7c6186ce36f33d87ee7fc6c512a950a86ca252c16c62')
    grade = read('alder_test.json','a11b13eeff2c56754ba76f74d405a85ad3891e7f8ba9015a0e901adc3ed70b56')
    bounds,gaps = [],[]
    for line,r in zip(data.splitlines(),json.loads(grade)['results'],strict=True):
        item = json.loads(line)
        record = zlib.decompress(base64.b64decode(item['data']))
        assert sha256(record).hexdigest()==item['sha']
        o = json.loads(record)
        assert item['seed']==o['seed']==r['seed']
        X,arms,k = o['source'],o['arms'],o['k']
        cmd = arms['live']['program']['commands']
        rows = [v['row'] for v in arms['live']['calls']]
        assert len(rows)==len(cmd)==k
        for mode in ('direct','open','sgd'):
            assert cmd==arms[mode]['program']['commands']
        for mode in ('direct','open','dense','live'):
            assert r['arms'][mode]['rank']==k and r['arms'][mode]['error']<1e-5
        assert r['arms']['sgd']['rank']<=o['n']<k
        assert r['arms']['add']['rank']==o['n']
        bounds.append(certify_rows(X,cmd,rows))
        checks = {w['scope']:w for w in r['witnesses']}
        for m,rank in enumerate(r['spans'],1):
            now = indicators(X,m)
            ker = now.nullspace()
            assert k-len(ker)==rank
            if m>1 and rank>r['spans'][m-2]:
                w = checks.pop(m)
                j = w['index']
                assert w['ok'] and w['blind']<=1e-9 and w['effect']>=1e-10
                assert sum(bool(a) for a in cmd[j])==m
                cert = gap(prev,rows[j])
                assert cert>F(1,10**10) and k>=2**m
                gaps.append(float(cert))
            prev = ker
        assert not checks and not ker
    assert len(bounds)==12 and len(gaps)==24
    print('largest inverse residual bound',max(bounds))
    print('exact old nullspaces checked',len(gaps),'smallest certified gap',min(gaps))


if __name__=='__main__':
    assert __debug__
    constant()
    ledger()
    proof()
