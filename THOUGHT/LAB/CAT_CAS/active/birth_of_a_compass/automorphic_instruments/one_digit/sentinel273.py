"""Exploratory check on a normalized two-wave sum with the logged detector.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify273.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 derive a shared invariant before opening either Fourier chain
BRANCH_STATUS: OPEN
OFF_MOONSHOT: two signed coefficients on the archived odd Picard series
OFF-FRAME: arithmetic synthesis, coherent readout and existing windows only
"""
from itertools import product
import json
from flint import arb, ctx
from field273 import reference, T, up, down
from peel227 import encoded, lock, mode, need, save


def response(row, h, sharpen):
    lo, loss = reference(row, True, h)
    hi, cost = reference(row, True, h, upper=True)
    if sharpen:
        # The even partner is still on the ramified eigenline for T_(1+i).
        # Its coefficient at 1+i is -x/2. Use |x| <= 3/sqrt(2)
        # from the sup norm of that operator. Four associates on this shell.
        s = arb(5).sqrt()
        cap = row["ratio"]*(s+1/s)/4
        rt = arb(2).sqrt()
        z = 2*arb.pi()*h*rt*arb(1).sin()
        delta = 4*(cap*rt-3/(2*rt))*h*(35-z).exp()*(arb.pi()/(2*z)).sqrt()
        need(delta > 0, "improved envelope")
        loss -= delta
        cost -= delta
    need(lo > loss and loss > 0 and cost > 0, "positive reference")
    return [lo-loss, hi+cost]


def contrast(boxes, rows, h, sharpen):
    # q/p is fractional linear separately in all four positive inputs.
    # Keep the same p in numerator and denominator. The extrema occur at corners.
    inputs = [response(r, h, sharpen) for r in rows]
    labels = [[arb(t)/T for t in b["mode13"]] for b in boxes]
    lo, hi = [], []
    for a, b, x, y in product(*inputs, *labels):
        p, q = a+b, x*a+y*b
        need(q > p and p > 0, "finite positive log")
        k = ((q+p)/(q-p)).log()
        lo.append(down(k*T))
        hi.append(up(k*T))
    return [min(lo), max(hi)]


def run():
    ctx.prec = 288
    boxes, rows, walls = [json.loads(lock(s+"271.json"))["rows"][:2]
                          for s in ("tight", "field", "wall")]
    for box, row, wall in zip(boxes, rows, walls, strict=True):
        need(row["seed"] == box["seed"] == wall["seed"] and
             wall["inside"] and box["simple"], "prior window")
    p = 12*T//1000
    out = {}
    for sharpen in (False, True):
        a, b = [contrast(boxes, rows, h, sharpen) for h in (7, 8)]
        d = a[0]-b[1]
        out["sharpened" if sharpen else "broad"] = dict(
            height7=a, height8=b, drift_lower=d, measured_lower=d-4*p, slack=d-8*p)
    print(out)
    need(out["broad"]["slack"] < 0 < out["sharpened"]["slack"], "two-world edge")
    return dict(per_log=p, scale=T, pure_upper=4*p, logs=4, signed_samples=80, **out)


if __name__ == "__main__":
    create = mode()
    save("sentinel273.json", encoded(run()), create)
