"""Post-score bound on the number of rounds of safe information access.

FRAME: readout
OFF-FRAME: power-only calibration of a terminal weight edit on isolated NativeEigenCore instances
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error parallax_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, make an experiment admissible by eliminating a physically realizable alternative
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated exposure limit on random models with an exact service archive
"""
from collections import Counter
import json
import numpy as np

from audit_graft import ROOT, digest, open_record
from audit_parallax import KIND, PIN
from parallax import coordinates, bins, clear, decode
from climb_proof import extract_locked_skeleton, certify_lean_source, verify_repair_preserves_lock


def one_round(pure,star):
    rows = coordinates(pure,star)
    n,d = rows.shape
    assert n == 2**(d-1)
    assert max(abs(np.linalg.norm(rows,axis=1)-1)) < 1e-12
    p = int(np.argmax(pure))
    # All commands below can be specified before receiving a single live bin.
    tests = []
    for k in range(d):
        if k == p:
            continue
        w = np.zeros(d,complex)
        w[p],w[k] = 1,1j
        w /= np.sqrt(32*(abs(rows[0,k])**2+abs(rows[0,p])**2))
        tests.append(w)
    fixed = np.stack(tests)
    assert max(np.linalg.norm(fixed,axis=1))<=1
    power = abs(rows@fixed.T)**2
    assert power.max() <= 1/16+1e-12 and clear(power).all()
    assert len(np.unique(bins(power),axis=0)) == n
    # Slower argument valid for any finite set of distinct normalized rays.
    gram = abs(rows@rows.conj().T)**2
    np.fill_diagonal(gram,0.)
    m = float(gram.max())
    assert 0 <= m < 1
    gain = (3-m)/2
    scaled = gain*abs(rows@rows.conj().T)**2
    assert scaled.max() <= 1.5+1e-12
    assert np.array_equal(scaled>=1,np.eye(n,dtype=bool))
    return fixed,n,float(power.max()),float(abs(power*32-1).min()),float(abs(scaled-1).min())


def replay():
    pins = {
        'parallax.holo':'b63d6ecadea04610ef8c1c486096370837f1448e659bd0571dacc4acadc0cdb0',
        'parallax_decisions.json':'1ef643e0795777d21bd416375662218b2563771804dcb784403811307774e3eb',
        'parallax_test.json':'2226efadf9ed852668be502a29c2cfb84d71e4920dc0bfd13c9a69b4273b4cf7',
        'parallax_pairs.json':'9b9f962c968e8a8487380758212a9d46c4c9c1e19c35e2f93a6c750565139754',
    }
    blobs = {f:(ROOT/f).read_bytes() for f in pins}
    assert all(digest(blobs[f])==h for f,h in pins.items())
    seal = open_record(blobs['parallax.holo'],pins['parallax.holo'],KIND)
    assert seal['plan'] == PIN and seal['decisions']==pins['parallax_decisions.json']
    data = json.loads(blobs['parallax_decisions.json'])['families']
    audit = json.loads(blobs['parallax_test.json'])
    assert audit['seal'] == pins['parallax.holo']
    sizes,peaks,first,second = [],[],[],[]
    depths = Counter()
    for label,items in data.items():
        for item,t in zip(items,audit['families'][label],strict=True):
            fixed,n,peak,gap,margin = one_round(item['pure'],item['star'])
            recorded = np.stack([decode(w['w']) for w in item['arms']['analytic']['trace']])
            assert np.array_equal(fixed,recorded)
            assert all(g['success'] for g in t['grades'].values())
            sizes.append(n)
            peaks.append(peak)
            first.append(gap)
            second.append(margin)
            depths[t['graph']['depth']] += 1
    assert depths == {1:5,2:7,3:4} and sum(sizes) == 5120
    print('rays',sum(sizes),'depths',depths,'peak',max(peaks),
          'minimum gaps in bin units',min(first),min(second))


def proof():
    src = (ROOT/'Parallax.lean').read_text()
    lock, key = extract_locked_skeleton(src)
    assert key == 'edde89217d32a2262de0630fc183479e1e4876f2f39f4edb85e35237e03503f3'
    assert lock.count('<PROOF_SLOT:') == 4
    bad = src.replace('(3 - m)/2', '(4 - m)/2')
    assert bad != src and not verify_repair_preserves_lock(lock, bad)[0]
    result = certify_lean_source(src, original_locked_source=lock)
    assert result.passed and result.status == 'lean_kernel_verified'
    assert result.compiler_output.count("'Parallax.") == 4 and 'sorry' not in result.compiler_output
    print(result.status, result.certificate_sha256, result.compiler_output)


if __name__ == '__main__':
    assert __debug__
    replay()
    proof()
