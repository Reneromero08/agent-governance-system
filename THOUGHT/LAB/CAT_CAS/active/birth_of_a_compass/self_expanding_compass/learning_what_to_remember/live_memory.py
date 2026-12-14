"""Audit the historical and new proof statements with the CURRENT unmodified auditor.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_memory.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when to preserve an observation for a later decision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded public calibration histories with a one-way memory channel
"""
from pathlib import Path
from sys import argv
from evidence import ROOT,check,source,digest,seal
from merge_cold import verify_law
from archived_reader import PATH,PIN,LAB
from formalgen import lean_certifier
from FORMALGEN.formalgen import lean_certifier as shared
from CAT_CAS._lib import compass_verification
import verifier
import inquiry_base


def run(mode):
    current = digest((LAB/PATH).read_bytes())
    check(Path(lean_certifier.__file__).resolve()==Path(shared.__file__).resolve()==LAB/PATH and
          verifier.certify_lean_source is inquiry_base.certify_lean_source is lean_certifier.certify_lean_source
          and compass_verification.certify_lean_source is shared.certify_lean_source
          and current==verifier.AUDITOR,'Mixed auditor')
    raw = (ROOT.parent/'learning_to_inquire'/'reader3.holo').read_bytes()
    old = inquiry_base.open_record(raw,
        '27c074027052a8c372851320c89c1ee568e93c3e22cd5c1c1129b1eb0d9fce53',inquiry_base.KIND)
    check(inquiry_base.wrap(inquiry_base.KIND,old)==raw and
          old['runtime']==inquiry_base.hashes(*inquiry_base.FILES),'Inquiry source changed')
    live = inquiry_base.certificate()
    check(old['proof']['auditor']==PIN and live['auditor']==current and
          live==dict(old['proof'],auditor=current),'Different proof beyond auditor identity')
    future = verify_law()
    check(current==digest((LAB/PATH).read_bytes()),'Auditor changed mid-run')
    print('current',current,'historical',PIN,'verified',future['proof']['dependencies'],flush=True)
    # Keep the measured auditor hash separately from the semantic
    # receipt. Replays with a different verifier must prove the same
    # obligations and explicitly identify their own current version.
    facts = {k:v for k,v in live.items() if k!='auditor'}
    seal('merge_law.holo',mode,dict(archive=PIN,shared=facts,future=future,
         code=source('archived_reader.py','merge_cold.py','live_memory.py')))


if __name__=='__main__':
    run(argv[1])
