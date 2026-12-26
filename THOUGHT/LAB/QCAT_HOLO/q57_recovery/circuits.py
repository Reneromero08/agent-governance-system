"""Public periodic encoders, exact loss masks and matching interventions."""
from pathlib import Path
import hashlib
import json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GATE = ROOT/"_research/gates/qch-recovery"
PANELS = {"ring16-burst4-q57": (16, 4), "ring16-split2-q57": (16, 2),
          "ring64-burst4-q57": (64, 4)}
COUNT = 12
TOL = 2e-7


def require(ok, message):
    if not ok:
        raise ValueError(message)


def wire(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, obj, compact=False):
    data = wire(obj) if compact else json.dumps(obj, indent=2, sort_keys=True, allow_nan=False).encode()
    with path.open("xb") as f:
        f.write(data+b"\n")


def schedule(n):
    """Layer order is split gates first, then the disjoint pair unitaries."""
    require(n >= 2 and n & (n-1) == 0, "power of two")
    for power in range(1, n.bit_length()):
        width = 1 << power
        for i in range(width//2):
            yield width, "W", i
        if width >= 4:
            for k in range(1, width, 2):
                yield width, "U", k


def haar(rng, columns):
    import numpy as np
    shape = (4, columns)
    x = rng.normal(size=shape) + 1j*rng.normal(size=shape)
    q, r = np.linalg.qr(x, mode="reduced")
    z = np.diag(r)
    result = q * (z/np.abs(z))
    require(np.max(np.abs(result.conj().T@result-np.eye(columns))) < 1e-12, "invalid gate")
    return result


def draw(rng, n):
    return {key:haar(rng, 2 if key[1] == "W" else 4) for key in schedule(n)}


def gate_hash(gates):
    h = hashlib.sha256()
    for gate, matrix in gates.items():
        h.update(wire(gate))
        h.update(matrix.astype("<c16", copy=False).tobytes())
    return h.hexdigest()


def masks(n, size, start):
    offsets = range(4) if size == 4 else (0, 5)
    return [tuple(sorted((start+i+shift) % n for i in offsets)) for shift in (0,n//2)]


def active_gates(n, mask):
    """Forward dependency sets for constructing off-cone controls only."""
    deps = [set()]
    for w,kind,k in schedule(n):
        if kind == "W":
            if k == 0:
                children = []
            children += [deps[k] | {(w,kind,k)}]*2
            if k == w//2-1:
                deps = children
        else:
            j = (k+1) % w
            deps[k] = deps[j] = deps[k] | deps[j] | {(w,kind,k)}
    return set().union(*(deps[i] for i in mask))


def questions(seed, panel, controls):
    import numpy as np
    n,size = PANELS[panel]
    for i in range(COUNT):
        def rng(tag):
            h = digest(wire([seed, panel, i, tag]))
            return np.random.default_rng(int(h,16))
        gates = draw(rng("base"), n)
        jobs = masks(n, size, int(rng("mask").integers(n)))
        if not controls:
            yield i, gates, jobs, 0
            continue
        other = draw(rng("control"), n)
        relevant = active_gates(n, jobs[0])
        missing = gates.keys()-relevant
        root = (2,"W",0)
        require(missing and root in relevant, "control must change gates")
        yield i, {**gates, root:other[root]}, jobs[:1], 1
        yield i, {k:(other[k] if k in missing else v) for k,v in gates.items()}, jobs[:1], len(missing)
