"""Produce checkable exclusions from existing replies only. Does not select or run new probes.

FRAME: readout
OFF-FRAME: identify the original tape batch within a declared finite model set
CARRIER: catalytic_tape
REPRO: bash audit_redial.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 generate a separating experiment from compatible histories
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite observer contract, no deployment or general identifiability claim
"""
from itertools import combinations
from pathlib import Path
from hashlib import sha256
import json
import sys

from kinetic_bank import encode
from formalgen.lean_certifier import certify_lean_source

HERE = Path(__file__).resolve().parent


def exclusion(predictions,answers):
    # Inputs are indexed by one shared author ordering and by question.
    if set(answers)!=set(predictions) or not predictions:
        raise ValueError('incomplete transcript')
    questions = sorted(answers)
    n = len(predictions[questions[0]])
    if not n or any(len(predictions[q])!=n for q in questions):
        raise ValueError('inconsistent roster')
    matching = {q:{i for i in range(n) if predictions[q][i]==answers[q]} for q in questions}
    survivors = set.intersection(*matching.values())
    log = dict(survivors=sorted(survivors),matches={q:sorted(matching[q]) for q in questions})
    if survivors:
        # Even a singleton is conditional on coverage of the roster.
        return dict(log,status='compatible')
    for length in range(1,len(questions)+1):
        cores = [c for c in combinations(questions,length)
                 if not set.intersection(*(matching[q] for q in c))]
        if cores:
            certificate = [next(q for q in cores[0] if i not in matching[q]) for i in range(n)]
            if any(predictions[q][i]==answers[q] for i,q in enumerate(certificate)):
                raise ValueError('invalid exclusion')
            return dict(log,status='reopen',size=length,cores=cores,exclusion=certificate)
    raise AssertionError('missing contradiction')


def main(mode):
    cert = certify_lean_source((HERE/'RedialConsistency.lean').read_text())
    if not cert.passed or cert.status!='lean_kernel_verified':
        raise ValueError(cert.compiler_output)
    src = (HERE/'redial_records.json').read_bytes()
    doc = dict(parent=sha256(src).hexdigest(),proof=[cert.certificate_sha256,cert.compiler_output],cases={})
    for panel in json.loads(src)['panels'].values():
        for row in panel['cases']:
            pred = {k:p['predictions'] for k,p in row['plans'].items()}
            answers = {k:r['outside_reply'] for k,r in row['checks'].items()}
            out = exclusion(pred,answers)
            for i in range(8):
                good = exclusion(pred,{q:p[i] for q,p in pred.items()})
                if i not in good['survivors']:
                    raise ValueError('falsely excluded member')
            out['distinct_packets'] = len({p['wire'] for p in row['plans'].values()})
            doc['cases'][str(row['seed'])] = out
            print(row['seed'],out['status'],out.get('size'),out['distinct_packets'])
    data = encode(doc)+b'\n'
    path = HERE/'redial_conflicts.json'
    if mode=='write':
        with path.open('xb') as f:
            f.write(data)
    if path.read_bytes()!=data:
        raise ValueError('inconsistent transcript certificate')


if __name__=='__main__':
    main(sys.argv[1] if len(sys.argv)>1 else 'check')
