"""Bind the archived sensor to a checked four-coordinate parity trade.

FRAME: readout
OFF-FRAME: anonymous aggregate readings of archived image and source data
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_wicker.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, learning an experimental language by reusing prediction errors
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""

from climb_proof import ROOT, extract_locked_skeleton, certify_lean_source, verify_repair_preserves_lock
from audit_vantage import open_record, digest
from wicker import predict
from wicker_witness import search


if __name__ == '__main__':
    assert __debug__
    raw = (ROOT/'wicker.holo').read_bytes()
    pin = '7190a2ecb61749ccb5782757ee42249403790115c5e1f7f10eedcf12f1cbe872'
    data = open_record(raw, pin, 'compass.wicker.v1')
    run = data['ink'][3]['runs']['live']
    assert search(run, 15) == dict(step=15, base=1, bits=(0, 1, 2, 3), actual=28, rival=24)
    for word in range(65536):
        x0, x1, x2, x3 = ((word >> j) & 1 for j in range(4))
        assert x3 ^ predict(run['program']['gates'], word) == (x3+x0+x2+x0*x1) % 2
    src = (ROOT/'Wicker.lean').read_text()
    lock, key = extract_locked_skeleton(src)
    assert key == 'b9dd1810038e07941e6cd59b95c3af93ac899bb959a77a128a0b72114370f28c'
    bad = src.replace('+ 4 := by', '+ 5 := by')
    assert bad != src and not verify_repair_preserves_lock(lock, bad)[0]
    result = certify_lean_source(src, original_locked_source=lock)
    assert result.passed and result.status == 'lean_kernel_verified'
    assert result.compiler_output.count("'Wicker.") == 2
    print(result.status, result.certificate_sha256, result.compiler_output)
