"""Audit existence of a linked witness across all reachable states, without fitting.

FRAME: readout
OFF-FRAME: destructive comparison of archived signals with no reset during a decision
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B alloy_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, learning to preserve distinctions during construction of a new probe
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference with simulated consuming reads
"""
from collections import Counter
from itertools import combinations

from audit_alloy import ROOT, PLAN, TRAIN, DEPLOY, digest, open_record, data, json, policies
from alloy import ROOT as START, PEOPLE, choose, MODES
from verify_alloy import Audit
from climb_proof import extract_locked_skeleton, certify_lean_source, verify_repair_preserves_lock


def census(strip, live, weights):
    meter = Audit(strip)
    signals = meter.tests
    critical = {}
    seen = set()
    openings = []
    totals = Counter()
    bounds = (1<<9)-1

    def cut(e):
        return (1<<8)|1|sum(1<<(x+1) for x in e)

    def common(e,i,j):
        key = (e,i,j)
        if key not in critical:
            meet = bounds
            options = cut(e)
            for triple in combinations([t for t in range(9) if options>>t&1],3):
                m = signals[triple]
                if (m>>i ^ m>>j)&1:
                    meet &= sum(1<<t for t in triple)
            critical[key] = meet
        return critical[key]

    def explore(g,e):
        # Any two links need two new non-singleton branches per level
        # and a choice of the next action in each of the last two branches.
        if g.bit_count()<4 or len(e)<3 or (g,e) in seen:
            return
        seen.add((g,e))
        cols = {v:g&meter.column(e,v) for v in e}
        for idx,a in enumerate(e):
            u = cols[a]
            v = g^u
            nxt = tuple(b for b in e if b!=a)
            explore(u,nxt)
            explore(v,nxt)
            if min(u.bit_count(),v.bit_count())<2:
                continue
            twins = [b for b in e if a!=b and cols[b]==u]
            if not twins:
                continue
            totals['same'] += 1
            for h in [u,v]:
                for c in nxt:
                    if abs(idx-e.index(c))!=1:
                        continue
                    mask = meter.column(nxt,c)
                    for i,j in combinations([x for x in PEOPLE if h>>x&1],2):
                        if not ((mask>>i ^ mask>>j)&1):
                            continue
                        if any((cols[p]>>i ^ cols[p]>>j)&1
                               for k,p in enumerate(e) if abs(k-idx)>1):
                            continue
                        meet = common(e,i,j)
                        assert meet!=bounds and not (meet>>(a+1)&1)
                        lost = [b for b in twins if meet>>(b+1)&1]
                        if lost:
                            assert all(not meter.exposed(tuple(x for x in e if x!=b),i,j)
                                       for b in lost)
                            assert c not in lost
                            openings.append(((g,e,a),(h,nxt,c),lost[0],i,j))
                            break

    explore((1<<24)-1,START)
    starts = {r[0] for r in openings}
    chains = [r for r in openings if r[1] in starts]
    totals.update(states=len(seen),links=len(openings),chains=len(chains))
    # Separate losses caused by consumption from intrinsic ambiguity.
    active = {}
    for group,edges,cols,a in live:
        e = tuple(edges)
        totals['visited'] += 1
        for m in ('reset','first','second'):
            totals['changed_'+m] += int(choose(m,weights[m],tuple(group),e,tuple(cols))!=a)
        after = tuple(v for v in e if v!=a)
        col = meter.column(e,a)
        gains = Counter()
        for i,j in combinations(group,2):
            if (col>>i ^ col>>j)&1:
                continue
            meet = common(e,i,j)
            if meet!=bounds and meet>>(a+1)&1:
                assert not meter.exposed(after,i,j)
                assert (i,j) not in active
                active[i,j] = a
                gains['dropped'] += 1
        if gains['dropped']:
            totals['decisions_with_loss'] += 1
            for m in MODES[1:]:
                if choose(m,weights.get(m),tuple(group),e,tuple(cols))!=a:
                    totals['different_'+m] += 1
        totals.update(gains)
    totals['intrinsic'] = sum(common(START,i,j)==bounds for i,j in combinations(PEOPLE,2))
    return totals,chains[:1]


def main():
    # The two initial catalogs are observationally identical. The good
    # first action in one destroys every separator in the other.
    def example(b):
        x = (0,6,2)
        a = Audit((x+(0,)*5,b+(0,)*5))
        return [a.tests[t] for t in [(0,1,2),(1,2,3),(0,2,3),(0,1,3)]]
    assert example((0,6,4))==[0,3,1,0] and example((5,6,2))==[0,3,3,2]
    packet = (ROOT/'alloy.holo').read_bytes()
    saved = open_record(packet,'09b80b5139666fcee2e898a82031826d9e6f6365267c0dce3890adfb41eb85d2',DEPLOY)
    trained = open_record((ROOT/'alloy_policy.holo').read_bytes(),
        '1b3c138ce595cb22095b6db1fb9caffe9cdccd996c6e644a3d2b8a80244ee482',TRAIN)
    weights = policies(trained['train'])
    receipt = (ROOT/'alloy_ledger.json').read_bytes()
    assert digest(receipt)=='929c849d3480c774b6e7eed30890008b3e98cbd11931381a6a385e8faf1318dd'
    ledger = json.loads(receipt)
    seen = set()
    data(0,seen)
    for j,key in enumerate(json.loads(PLAN.read_bytes())['holdouts'],1):
        meta,signals = data(j,seen)
        summary = Counter()
        for t,(panel,payload,case) in enumerate(zip(signals,saved[key],ledger[key]['cases'],strict=True)):
            assert payload['file']==meta[t]
            stats,path = census(panel,payload['plans']['live'],weights)
            assert case['scores']['live']['pairs']==stats['intrinsic']+stats['dropped']
            assert case['optimum']>=stats['intrinsic']
            if path and not summary['chains']:
                print('first double',key,t,path,flush=True)
            summary.update(stats)
            summary['files_single'] += int(stats['links']>0)
            summary['files_double'] += int(stats['chains']>0)
        print(key,summary,flush=True)
    source = (ROOT/'Alloy.lean').read_text()
    skeleton,pin = extract_locked_skeleton(source)
    assert pin=='57afd7bb034199fd2fed15613d4ba26a5e8f6a1bb8cf2e721eab3e5adddc04d4'
    mutation = source.replace('run a p = run b p','run a p = 0')
    assert mutation!=source and not verify_repair_preserves_lock(skeleton,mutation)[0]
    result = certify_lean_source(source,original_locked_source=skeleton)
    assert result.passed and result.status=='lean_kernel_verified'
    assert result.compiler_output.count("'Alloy.")==2 and 'sorry' not in result.compiler_output
    print(result.status,result.certificate_sha256,result.compiler_output)


if __name__=='__main__':
    main()
