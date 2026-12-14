"""Test smaller writes on new inputs and check two conditional preservation lemmas.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B audit.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, preserve the actual inherited representation when the learning capacity changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible neural write stress test, no policy promotion
"""
from pathlib import Path
import sys

from run import (HERE, PIN, SOURCE, check, digest, fit, fresh_read, ident,
                 legacy_read, live, np, open_record, pack, torch, w)
from CAT_CAS._lib.compass_verification import proof
from FORMALGEN.formalgen import extract_locked_skeleton, verify_repair_preserves_lock

LAW = 'afae8a31fb9c782601247d1bc5b40516e7cb466b2301cfcdbc8a627e23909117'
PINNED = '2ea24882dbf5f49fadef171579abdd2b02caf45663eeed8df6c046aa8aa62373'


def audit(mode):
    check(mode in ('record','check'),'Use check or record')
    src = HERE/'Columns.lean'
    skeleton,lock = extract_locked_skeleton(src.read_text())
    check(skeleton.count('PROOF_SLOT:')==2 and verify_repair_preserves_lock(skeleton,src.read_text())[0]
          and digest(src.read_bytes())==LAW,'Altered statements')
    theorem = proof(src,['Columns.preserve','Columns.unused'])
    check(theorem['status']=='lean_kernel_verified' and theorem['sha256']==LAW,'Unverified lemma')
    main = open_record((HERE/'retention.holo').read_bytes(),PINNED,'compass.preserved_aperture.v1')
    check(main['reader']==digest((HERE/'run.py').read_bytes()) and
          main['source']==SOURCE==digest(Path(w.__file__).read_bytes()) and main['pin']==PIN,'Source mismatch')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(251)
    weights = live.read("revision.holo",PIN,live.WEIGHTS)['weights']
    check(main['weights']==ident(weights) and live.UNIT==2**-17,'Wrong parent or scale')
    parent = w.WidenedAperture.widen_from_16(weights,d_new=24,seed=20261214)
    # Disjoint checks in every legacy view plus the five actual schedule prompts.
    extra = list(enumerate(w.random_phasors(18*128,16,615450).split(128)))
    extra.append((main['legacy'][-1][0],live.prompts()))
    with torch.no_grad():
        expected = legacy_read(parent,extra)
    runs = []
    for seed in (615451,615452,615453):
        fresh = list(enumerate(w.random_phasors(600,24,seed).split(200)))
        digits = torch.tensor(np.random.default_rng(seed).integers(0,4,600),dtype=torch.double)
        with torch.no_grad():
            base = fresh_read(parent,fresh)
            target = base+digits*live.UNIT/3
        after,report = fit(weights,[],fresh,target,True)
        with torch.no_grad():
            actual = fresh_read(after,fresh)
            err = (legacy_read(after,extra)-expected).abs().max().item()
            correct = int((((actual-base)*3/live.UNIT).round()==digits).sum())
            report.update(seed=seed,digits=correct,kept=len(expected),worst=err.hex(),
                          new_error=(actual-target).abs().max().item().hex())
            print(seed,correct,err,report['history'][-1],flush=True)
            check(err<3e-12 and correct==600 and report['start']==main['rollback'] and
                  (actual-target).abs().max().item()<3e-12,'Repeat failed')
            runs.append(report)
    data = dict(lean=theorem,lock=lock,parent=PINNED,unit=live.UNIT.hex(),runs=runs,
                reader=digest((HERE/'audit.py').read_bytes()))
    path = HERE/'audit.json'
    raw = pack(data)+b"\n"
    if mode=='record' and not path.exists():
        with path.open('xb') as out:
            out.write(raw)
    check(path.read_bytes()==raw,'Replay mismatch')
    print(digest(raw))


if __name__=='__main__':
    audit(*sys.argv[1:])
