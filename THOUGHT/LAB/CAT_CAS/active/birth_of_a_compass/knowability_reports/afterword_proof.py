"""FormalGen checks reachable ends and closed answer classes.

FRAME: readout
OFF-FRAME: endpoint audits on anonymous finite histories
CARRIER: catalytic_tape
REPRO: python3 -B audit_afterword.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learning signed tests and reusing their failures as probes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software models, no hardware claim
"""
from climb_proof import (ROOT, extract_locked_skeleton, certify_lean_source,
                         verify_repair_preserves_lock)


def verify(name,pinned,n,old,new):
    source = (ROOT/(name+'.lean')).read_text()
    lock,pin = extract_locked_skeleton(source)
    assert pin==pinned
    assert lock.count('<PROOF_SLOT:')==n
    mutant = source.replace(old,new)
    assert mutant!=source and not verify_repair_preserves_lock(lock,mutant)[0]
    result = certify_lean_source(source,original_locked_source=lock)
    print(result.status, result.compiler_output)
    assert result.passed and result.status=='lean_kernel_verified'
    assert result.compiler_output.count("'"+name+".")==n and 'sorry' not in result.compiler_output
    print(pin,result.certificate_sha256,'mutation rejected')


if __name__=='__main__':
    assert __debug__
    verify('Afterword','823f7b8c63848b8527384d47d873469b6af93492ae4ed54c13bdf6b334174831',
           4,'z = x := by','z = z := by')
    verify('AfterwordTree','741c217c069ba4ee906001c269725a132ad7d02daf5218027558ddee4f4a753b',
           3,'classes.length + 1','classes.length + 0')
