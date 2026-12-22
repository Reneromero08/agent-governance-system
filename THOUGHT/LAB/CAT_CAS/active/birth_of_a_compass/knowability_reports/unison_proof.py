"""Check compatibility of product contexts on the already sealed sensor banks.

FRAME: readout
OFF-FRAME: recovery of finite mixtures from independent groups of linked replies
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B unison_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, synthesize instruments from invisible population differences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software reference, no hardware claim
"""
from collections import defaultdict
from itertools import combinations, combinations_with_replacement, product
from audit_unison import ROOT, KIND, SPECS, calibrate, digest, open_record, np
from climb_proof import extract_locked_skeleton, certify_lean_source, verify_repair_preserves_lock


def contexts(tensor, design):
    wires = [(i,) for i in range(tensor.shape[2])]
    chosen = set()
    out = []
    for stage in design['stages'][:2]:
        pool = sorted({tuple(sorted(a+b)) for a,b in combinations_with_replacement(wires,2)})
        if out:
            pool = sorted(set(pool).union(wires))
        raw = {w:tensor[:,:,list(w)].prod(2,dtype=np.int32) for w in pool}
        means = {w:tuple(x.sum(1)) for w,x in raw.items()}
        chosen.update(means[tuple(w)] for w,_,_ in stage['steps'])
        variants = defaultdict(list)
        wires = []
        for w in pool:
            if means[w] in chosen:
                variants[means[w]].append(w)
                wires.append(w)
        assert len(wires)==stage['installed']
        total = different = 0
        witness = None
        for group in variants.values():
            for u,v in combinations(group,2):
                total += 1
                a,b = raw[u],raw[v]
                left = ((a-b)*a).sum(1)
                right = ((a-b)*b).sum(1)
                gap = ((a-b)**2).sum(1)
                assert np.array_equal(left-right,gap)
                changed = not np.array_equal(a,b)
                assert changed == bool(left.any() or right.any())
                different += int(changed)
                if changed and witness is None:
                    i = int(np.flatnonzero(gap)[0])
                    witness = (u,v,i,int(a[i].sum()),int(left[i]),int(right[i]))
        out.append((len(wires),total,different,witness))
    return out


def collective(spec, record):
    # Post hoc theorem check. Delete an entire subspace of allowed *internal*
    # responses, leave every previous public measurement in place. Restrict
    # attention to the already verified exhaustive dictionary.
    from verify_unison import standards, dictionary, kernel, exposes
    reps, perm = standards(*spec)
    lookup, groups = dictionary(reps, perm)
    mass = (4*spec[0],)*len(reps)
    old = {v for v,ws in groups.items() if len(ws[0])<=4} | {mass}
    v2 = kernel([mass]+[v for v,ws in groups.items() if len(ws[0])==2])
    v4 = kernel(old)
    forbidden = {v for v in old if exposes(v,v2) is not None}
    surviving = set(old)
    for v, words in groups.items():
        if len(words[0])<=6:
            # Three plus three has two silent intermediate means.
            surviving.add(v)
            continue
        for w in words:
            if v in surviving:
                break
            for split in combinations(range(1,8),3):
                a = (w[0],)+tuple(w[j] for j in split)
                b = tuple(w[j] for j in range(1,8) if j not in split)
                if lookup[a] not in forbidden and lookup[b] not in forbidden:
                    surviving.add(v)
                    break
    batch = record['designs']['live']['final']
    frontier = [lookup[tuple(w)] for w in batch if exposes(lookup[tuple(w)],v4) is not None]
    lost = kernel([mass]+sorted(surviving-{mass}))
    print('collective exclusion',spec,'surviving rank',len(reps)-len(lost),
          'exact channels lost',sum(y not in surviving for y in frontier),'of',len(frontier))
    if len(lost):
        row = list(map(int,lost[0]))
        nz = [(i,t) for i,t in enumerate(row) if t]
        w = next(a for a in batch if sum(t*lookup[tuple(a)][i] for i,t in nz))
        m = sum(t for _,t in nz if t>0)
        scores = [sum(abs(t)*lookup[tuple(w)][i] for i,t in nz if t*sign>0)
                  for sign in (1,-1)]
        assert sum(row)==0 and m>0 and scores[0]!=scores[1]
        print('signed standards',nz,'new wire',w,'scores',scores,'denominator',mass[0]*m)


def main():
    packet = (ROOT/'unison.holo').read_bytes()
    assert digest(packet)=='6e3fe1e1486e2d798ef75460bd4a216fa872675e166069d5c4f24a5568a7b5cd'
    records = open_record(packet,digest(packet),KIND)
    for spec in SPECS:
        a, labels = calibrate(*spec)
        record, = [r for r in records.values() if r['labels']==labels]
        modes = record['designs']
        collective(spec, record)
        q = modes['single']['stages'][0]['installed']
        # Each subsequent product of up to four wires reduces modulo y^3=y.
        bound = sum(sum(exp)<=4 for exp in product(range(3),repeat=q))
        assert modes['single']['stages'][-1]['rank'] <= bound < len(a)
        print('sites',spec[0],'wires',q,'ceiling',bound,'checks',contexts(a,modes['live']))
    s = (ROOT/'Unison.lean').read_text()
    k,p = extract_locked_skeleton(s)
    assert p=='e9756e0dbd320938cad2e487a9f5d24b8252ed81b3d67563c3a317fe0c6fef00'
    mutation = s.replace('p.1 = p.2 := by','p.1 = 0 := by')
    assert s!=mutation and not verify_repair_preserves_lock(k,mutation)[0]
    r = certify_lean_source(s,original_locked_source=k)
    assert r.passed and r.status=='lean_kernel_verified'
    assert r.compiler_output.count("'Unison.")==4 and 'sorry' not in r.compiler_output
    print(r.status,r.certificate_sha256,r.compiler_output)


if __name__=='__main__':
    main()
