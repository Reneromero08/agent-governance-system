"""Replay the frozen CATVM S3 binary interface into native phase attention.
From Lab root: python -B _refactor/hormigua_catvm_phase.py PROTOCOL.py SERVICE.py
Pass the two reviewed 6572b784 peer source files, in that order.
Only audit output is redirected from the service's usual file to stderr.
"""
import hashlib
import importlib.util
import pathlib
import subprocess
import sys
from unittest.mock import patch

import torch

sys.path.insert(0, "EIGEN_HOLO/eigen_buddy")
from core.attention import MultiHeadComplexAttention

WORKER = r"""
import contextlib
import sys
import types

protocol = types.ModuleType("catvm_s3_relation_protocol")
sys.modules[protocol.__name__] = protocol
exec(compile(sys.argv[1], "catvm_s3_relation_protocol.py", "exec"), protocol.__dict__)
service = types.ModuleType("catvm_s3_relation_service")
sys.modules[service.__name__] = service
exec(compile(sys.argv[2], "catvm_s3_relation_service.py", "exec"), service.__dict__)

class Audit:
    def __init__(self, path):
        assert path == "stderr-audit"
    def write_text(self, text, *, encoding):
        assert text == "" and encoding == "ascii"
    def open(self, mode, *, encoding):
        assert mode == "a" and encoding == "ascii"
        return contextlib.nullcontext(sys.stderr)

# Observe the actual forward/inverse stage arguments without changing processing.
stages = []
apply = service.Service.apply_stage
forward = service.Service.forward
reverse = service.Service.reverse

def observed_apply(self, current, subtracting):
    stages.append((current, subtracting))
    return apply(self, current, subtracting)

def observed_forward(self, depth, family):
    stages.clear()
    before = tuple(self.cells)
    result = forward(self, depth, family)
    assert tuple(self.cells) != before
    return result

def observed_reverse(self, depth, family, mutation=None):
    expected = list(reversed([stage for stage, sub in stages if not sub]))
    result = reverse(self, depth, family, mutation)
    assert len(expected) == depth * 4
    assert expected == [stage for stage, sub in stages if sub]
    print("CHECKED_INVERSE_STAGES", len(expected), file=sys.stderr)
    return result

service.Path = Audit
service.Service.apply_stage = observed_apply
service.Service.forward = observed_forward
service.Service.reverse = observed_reverse
sys.argv = ["catvm_s3_relation_service.py", "--mode", "inplace", "--audit", "stderr-audit"]
raise SystemExit(service.main())
"""

def centered(value):
    assert 0 <= value < 103
    return value - 103 if value > 51 else value

def decode(boundary_scalars):
    """The decoder cannot see the program, oracle, or service receipt."""
    scores = torch.tensor([centered(v) for v in boundary_scalars],
                          dtype=torch.float64) / 52
    b = MultiHeadComplexAttention(d_model=4, n_heads=1, geo_init=False).double().eval()
    with torch.no_grad():
        for w in b.parameters():
            w.zero_()
        b.qr.weight[0, 0] = b.kr.weight[0, 1] = b.vr.weight[0, 2] = b.or_.weight[0, 0] = 1
        x = torch.zeros(scores.numel(), 2, 4, dtype=torch.complex128)
        x[:, 0, 1], x[:, 0, 2], x[:, 1, 0] = -2j * scores, 1, 1
        y, si = b(x)
        assert torch.equal(si[:, 0, 1, 0], scores)
        with patch.object(torch, "sin", side_effect=torch.zeros_like), \
             patch.object(torch, "cos", side_effect=torch.ones_like):
            zero, _ = b(x)
        assert torch.equal(zero[0], zero[1])
        return torch.sign(y[:, 1, 0].imag).tolist()

def main(protocol_source, service_source):
    reviewed = (
        "041d9b705eafdf185ed3724aeb4ca5c92b7153a56ce80ae785a0ee7275e1bac2",
        "af4ed58332e1219819ab573bd3981511a35674a4e6e15a983dbbb3f6c6f16c4c",
    )
    if tuple(hashlib.sha256(s.encode()).hexdigest() for s in
             (protocol_source, service_source)) != reviewed:
        raise ValueError("Expected exact reviewed CATVM sources at 6572b784")
    spec = importlib.util.spec_from_loader("catvm_s3_relation_protocol", loader=None)
    p = importlib.util.module_from_spec(spec)
    exec(compile(protocol_source, "catvm_s3_relation_protocol.py", "exec"), p.__dict__)
    worker = [sys.executable, "-B", "-c", WORKER, protocol_source, service_source]
    ok = subprocess.run(worker, input=(
        p.request(p.RUN_INPLACE, 0, 256, 1, 1) +
        p.request(p.REUSE_INPLACE, 1, 256, 2, 2) +
        p.request(p.STOP, 2, 0, 0, 3)),
        capture_output=True, timeout=25, check=True)
    size = p.RESPONSE.size
    assert len(ok.stdout) == 3 * size
    a, b, stop = [p.response(ok.stdout[i:i + size]) for i in range(0, 3 * size, size)]
    assert [item["status"] for item in (a, b, stop)] == [p.STATUS_OK] * 3
    assert [item["generation"] for item in (a, b, stop)] == [1, 2, 2]
    assert a["flags"] == p.BOUNDARY_VALID | p.RESTORED
    assert b["flags"] == p.BOUNDARY_VALID | p.RESTORED | p.REUSE_FLAG
    audit = ok.stderr.decode("ascii").splitlines()
    for older in (0, 1):
        newer = older + 1
        events = [f"{older}:FORWARD_BEGIN", f"{older}:BOUNDARY_RETAINED_INTERNAL",
                  f"{newer}:RESTORATION_VERIFIED", f"{newer}:RESPONSE_WRITE_ATTEMPT"]
        indices = [audit.index(evt) for evt in events]
        assert indices == sorted(indices)
        assert "CHECKED_INVERSE_STAGES 1024" in audit[indices[1]:indices[2]]
    scalar_values = [a["boundary"], b["boundary"]]
    assert scalar_values == [45, 91]
    for family in (1, 2):
        omit = subprocess.run(worker, input=p.request(p.MISSING_INVERSE, 0, 256, family, 1),
                              capture_output=True, timeout=25)
        assert omit.returncode == 23 and omit.stdout == b"", omit.stderr
        assert b"RESTORATION_FAILED_CONTROL" in omit.stderr
    torch.set_num_threads(1)
    signs = decode(scalar_values)
    assert signs == [1, -1]
    print("CATVM in-place / reuse boundaries: 45, 91; centered: +45, -12")
    print("2/2 retained scalars released after same-backing exact inverse (1024 checked stages each)")
    print("2/2 omitted inverses failed with no binary response")
    print("Native attention recovered both signs; zero-phase outputs identical")
    print("Unequal magnitude: engineering handoff only, not a matched symmetry witness")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: hormigua_catvm_phase.py PROTOCOL.py SERVICE.py")
    main(*(pathlib.Path(arg).read_text() for arg in sys.argv[1:]))
