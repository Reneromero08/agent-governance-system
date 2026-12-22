"""Verify the exact minimum at each live challenge and a missed short experiment.

FRAME: readout
OFF-FRAME: blind calibration of text service lengths from byte strings
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_pleat.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, turning successful predictions into experiments against their assumptions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""

from climb_proof import ROOT, extract_locked_skeleton, verify_repair_preserves_lock, certify_lean_source
from audit_vantage import digest
from verify_pleat import unpack, evaluator, reference
from pleat import menu


def force(model, known):
    # Independent of the routing tree. Use only suffixes with
    # recorded integer residuals, never predict an unpaid reading.
    reps = model['reps']
    assert reps[0]=='' and known['']==model['start']
    tests = set(model['tests'])
    def observed(p):
        return {t:known[p+t]-known[p] for t in tests if p+t in known}
    bank = list(map(observed,reps))
    def check(p,i):
        sample = observed(p)
        for j,row in enumerate(bank):
            if i!=j:
                assert any(v!=row[t] for t,v in sample.items() if t in row)
    for i,p in enumerate(reps):
        check(p,i)
        for a,(j,d) in enumerate(model['rows'][i]):
            t = p+str(a)
            assert d==known[t]-known[p]
            check(t,j)
    return len(reps)


def claims(data):
    for name,rows in data.items():
        for j,row in enumerate(rows):
            live = row['traces']['live']
            sizes, old, novel = [], set(), []
            for c in live['checkpoints']:
                model = c['model']
                val = evaluator(model)
                last = c['end']-int(c['failure'] is not None)
                known = dict(live['memo'][:last])
                assert all(val(w)==v for w,v in known.items())
                sizes.append(force(model,known))
                if c['failure'] is not None:
                    w,v = live['memo'][last]
                    assert w==c['failure'] and w not in known and val(w)!=v
                    inventory = set(menu(model,'live',None))
                    assert w in inventory
                    novel.append(int(w not in old))
                    old.update(inventory)
            print(name,j,sizes,'new in menu',novel)
            if name=='quoted' and j in (0,2):
                c = live['checkpoints'][3]
                prefix = '2'*23+'1'
                challenge = prefix+'01'*2
                assert c['failure']==challenge and c['end']-c['start']==6 and novel[3]
                assert c['model']['reps'][36]==prefix
                q = c['model']['rows'][36][0][0]
                assert c['model']['rows'][q][1][0]==36
                assert evaluator(c['model'])(challenge)==76 and dict(live['memo'])[challenge]==78
            if name=='wrap':
                # Post hoc counterexample found by independent shortlex scan.
                meter = reference(name,j)
                assert c['failure'] is None and c['end']-c['start']==128
                assert '10' not in known and '0' in model['tests']
                assert known['1']==known['']==0 and known['0']==1
                assert all(meter(w)==val(w) for w in ['','0','1','2','3'])
                assert meter('10')==2 and val('10')==1
                width = 8*(j+1)
                # Reuse the old long discriminator to exclude the last state.
                assert known['1'+'0'*width]==width
                assert known['0'*(2*width)]-known['0'*width]==width+1
                assert all(known['0'*(a+1)]-known['0'*a]==1 for a in range(width))
                assert model['reps']==['0'*a for a in range(width+1)]

if __name__=='__main__':
    assert __debug__
    raw = (ROOT/'pleat.holo').read_bytes()
    assert digest(raw)=='225e23b866ae5c8e4dce918178608180b2e25f8e3796058af79805956f205fee'
    claims(unpack(raw))
    src = (ROOT/'Pleat.lean').read_text()
    lock,key = extract_locked_skeleton(src)
    assert key=='4c61e652771c70d5dfb0a4b7de30fea6bd4462cdb1611fc21663c10fa8d0a961'
    bad = src.replace('step (reps i) a \u2260 reps j := by','step (reps i) a = reps j := by')
    assert bad!=src and not verify_repair_preserves_lock(lock,bad)[0]
    proof = certify_lean_source(src,original_locked_source=lock)
    assert proof.passed and proof.status=='lean_kernel_verified'
    assert proof.compiler_output.count("'Pleat.")==2 and 'sorry' not in proof.compiler_output
    print(proof.status,proof.certificate_sha256,proof.compiler_output)
