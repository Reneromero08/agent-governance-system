"""Mechanical tests on invented data only. No challenge draw or policy ranking."""
import base64
import itertools
from pathlib import Path
import random
import sys

from . import storage as st, trial, grader, evidence as ev
from .evidence import check


def rejected(f):
    try:
        f()
    except ValueError:
        return
    raise AssertionError("bad input accepted")


def mechanics():
    rng = random.Random(918)
    for k, n in [(2, 4), (6, 8)]:
        src = {j: rng.randbytes(1021) for j in range(k)}
        points = {j: st.evaluate(src, j) for j in range(n)}
        for available in itertools.combinations(range(n), k):
            have = {j: points[j] for j in available}
            check(all(st.evaluate(have, j) == src[j] for j in range(k)), "wrong interpolation")
    framed = st.frame("demo", b"examined"*2048)
    for index in (0, 32, 40, -1):
        altered = bytearray(framed)
        altered[index] ^= 1
        rejected(lambda: st.unframe(bytes(altered)))
    data = {str(i): rng.randbytes(rng.choice([768, 3328])) for i in range(158)}
    edges = [(str(i-i%20), str(i)) for i in range(158) if i%20]
    for method in st.ARMS:
        payloads, layout = st.compile_images(data, edges, method)
        for _, lost in grader.mask_list():
            got = st.recover({i: p for i, p in enumerate(payloads) if i not in lost})
            check(got == {k: data[k] for k in grader.reachable(layout, lost)}, "missing record")
    check(ev.observer()[0] == {7}, "missing witness")
    print("All 34 interpolation sets, four tamper tests, 930 mask checks and observer passed.")


def smoke(base):
    # This chain has no connection to the board corpus.
    docs, edges = {}, []
    rng = random.Random(26)
    for i in range(99):
        k = f"MOCK-{i:014d}"
        card = b"## " + k.encode() + b"\n"
        if i:
            card += b"**Depends on** " + last.encode() + b"@" + ev.reference(docs[last]).encode() + b"\n"
            edges.append((k, last))
        docs[k] = card + rng.randbytes(1111).hex().encode() + b"\n"
        last = k
    jobs = [(a, b, y) for a, b in edges for x, y in edges if b == x][:96]
    data = {k: base64.b64encode(v).decode() for k, v in docs.items()}
    res, _ = trial.call("pack", "depth", base, data=dict(data=data, edges=edges))
    roots = [r["root"] for r in res["disks"]]
    buf, _ = trial.call("serve", "handoffs", base, data=dict(roots=roots, jobs=jobs))
    answers = grader.labels("handoffs", docs, jobs)
    grader.grade(buf, jobs, answers, docs, res["layout"])
    from _tools import holo_history as h
    with h.reader(h.holo_native.registry()["readers"]) as native:
        rejected(lambda: st.read(native, base/"0.holo", roots[1]))
    print("Native full readback, cold service, 93-mask grading and wrong-root rejection passed.")


if __name__ == "__main__":
    mechanics()
    if len(sys.argv) > 1:
        smoke(Path(sys.argv[1]).resolve())
