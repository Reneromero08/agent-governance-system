"""One process per service and panel. All circuits enter as public construction seeds."""
import json
import resource
import sys
import time
import numpy as np

from .circuits import PANELS, TOL, require, wire, questions, gate_hash


def validate(x):
    a = x.reshape(2,2,2,2)
    reference = np.trace(a,axis1=1,axis2=3)
    residual = max(float(abs(np.trace(x)-1)),float(np.linalg.norm(reference-0.5*np.eye(2))),
                   float(np.linalg.norm(x-x.conj().T)),max(0.,-float(np.linalg.eigvalsh(x)[0])))
    require(residual<TOL,"invalid two-qubit output")
    return residual


def report(x, stat):
    check = validate(x)
    bell = np.array([1.,0.,0.,1.])/np.sqrt(2)
    f = float((bell @ x @ bell).real)
    return dict(f=f, real=x.real.ravel().tolist(), imag=x.imag.ravel().tolist(),
                residual=check, work=stat)


def run(seed,panel,mode,control):
    n = PANELS[panel][0]
    is_oracle = mode == "oracle"
    if is_oracle:
        from .decoder import encoded, decode
    else:
        from .forecast import dense, dense_answer, evaluate
    results = []
    modeled_ns = 0
    for i, gates, masks, changed in questions(seed,panel,control):
        pin = gate_hash(gates)
        total = sum(v.nbytes for v in gates.values())
        started = time.perf_counter_ns()
        if mode == "dense":
            shared = dense(gates,n)
        elif is_oracle and n<=16:
            shared = encoded(gates,n)
        replies = []
        for mask in masks:
            if is_oracle:
                if n<=16:
                    x, stat = decode(shared,mask)
                    if not control:
                        alt, extra = decode(encoded(gates,n,mask),mask)
                        difference = float(np.linalg.norm(x-alt))
                        require(difference<=TOL,"wire pruning changed the decoded state")
                        stat.update(cross_error=difference, reduced=extra)
                else:
                    x, stat = decode(encoded(gates,n,mask),mask)
            elif mode == "dense":
                x, stat = dense_answer(shared,mask)
            else:
                x, stat = evaluate(gates,n,mask,mode)
            replies.append(report(x,stat))
        winner = int(len(replies)==2 and replies[1]["f"]>replies[0]["f"])
        modeled_ns += time.perf_counter_ns()-started
        results.append(dict(index=i, gates=pin, masks=masks, changed=changed, count=len(gates),
                            bytes=total, answers=replies, choice=winner))
    return results,modeled_ns


if __name__=="__main__":
    data = json.load(sys.stdin)
    def separate(event, args):
        if event == "open" and isinstance(args[0],(bytes,str)):
            blocked = ["predictions.json","outcomes.json","scores.json","host.json"]
            blocked.append("forecast.py" if data["mode"]=="oracle" else "decoder.py")
            require(not any(s in str(args[0]) for s in blocked), "cross-stage access")
    sys.addaudithook(separate)
    result, solve = run(**data)
    payload = wire(result)
    own = resource.getrusage(resource.RUSAGE_SELF)
    costs = dict(solve_ns=solve, user=own.ru_utime, system=own.ru_stime, rss_kib=own.ru_maxrss,
                 input_blocks=own.ru_inblock, output_blocks=own.ru_oublock, result_bytes=len(payload))
    sys.stdout.buffer.write(wire(costs)+b"\n"+payload)
