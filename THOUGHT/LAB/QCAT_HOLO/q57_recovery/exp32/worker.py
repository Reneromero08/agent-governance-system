"""Cold service and control workers. No timing is reused in a second trial."""
import json
import resource
import sys
import time

import numpy as np

from ..circuits import wire
from .receiver import compile_receiver
from .simulator import (check, generator, haar, literal, maxabs, packet_id,
                        public_code, secrets, stream)


def service(root, n, i, method):
    t0 = time.perf_counter_ns()
    code = public_code(root, n, i)
    fingerprint = packet_id(code)
    start = time.perf_counter_ns()
    prog = compile_receiver(code, method)
    ready = time.perf_counter_ns()
    probes = secrets(root, n, i)
    answers = (literal if n <= 8 else stream)(code, prog, probes)
    end = time.perf_counter_ns()
    score = check(answers, probes)
    result = dict(code=fingerprint, source_bytes=code.nbytes,
                  input_hash=packet_id(np.stack(probes)), **prog.bill(), **score)
    return result, dict(source=start-t0, compile=ready-start, operate=end-ready,
                        check=time.perf_counter_ns()-end)


def controls(root, n, i):
    from .independent import verify
    from .simulator import pack

    t0 = time.perf_counter_ns()
    code = public_code(root, n, i)
    probes = secrets(root, n, i)
    independent, predicted = verify(code)
    at = time.perf_counter_ns()
    right = compile_receiver(code, "qr")
    wrong = compile_receiver(public_code(root, n, i, "mismatch"), "qr")
    apply = literal if n <= 8 else stream
    changed = check(apply(code, wrong, probes), probes, allow_miss=True)
    t1 = time.perf_counter_ns()
    rotated = code.copy()
    hidden = haar(generator(root, n, i, "gauge"), 4, 4)
    rotated[-1] = (hidden @ code[-1].reshape(4, 8)).reshape(4, 2, 4)
    sham = check(apply(rotated, right, probes), probes)
    t2 = time.perf_counter_ns()
    cross = 0.
    if n <= 8:
        # Include the wrong-program branch and the rejected reference marginal.
        for p in (right, wrong):
            a = literal(code, p, probes)
            b = stream(code, p, probes)
            cross = max(cross, *(maxabs(x-y) for pair, other in zip(a, b, strict=True)
                                 for x, y in zip(pair, other, strict=True)))
    return dict(code=packet_id(code), input_hash=packet_id(np.stack(probes)),
                independent=independent, predicted=pack(predicted), wrong=changed,
                sham=sham, stream_error=cross), dict(oracle=at-t0, wrong=t1-at,
                sham=t2-t1, cross=time.perf_counter_ns()-t2)


def main():
    root, n, method = json.load(sys.stdin)
    if method == "diary":
        from .diary import audit
        out, times = [audit()], []
    else:
        rows = [controls(root, n, i) if method == "control" else service(root, n, i, method)
                for i in range(8)]
        out, times = zip(*rows, strict=True)
    payload = wire(out)
    bill = dict(peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                process_ns=time.process_time_ns(), timings=times, numpy=np.__version__,
                python=sys.version, output_bytes=len(payload))
    sys.stdout.buffer.write(wire(bill)+b"\n"+payload)


if __name__ == "__main__":
    main()
