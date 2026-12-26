"""Byte-exact resident storage. No side table is passed from layout to recovery."""
import functools
import itertools
import struct
import zlib
from collections import defaultdict
from hashlib import sha256

import numpy as np

from .evidence import check, digest

N = 8
DIRECT = ("flat", "replica", "frequency", "grouped", "rs3", "rs8", "rs_svd")
ARMS = (*DIRECT, "depth", "permuted", "white")
HEADER = struct.Struct(">HBBII")  # record number, required, evaluation point, size, piece size
BATCH = struct.Struct(">BI")
SLOT = ("evidence", "stream")


def mul(a, b):
    """GF(256) with modulus x^8 + x^4 + x^3 + x^2 + 1."""
    result = 0
    while b:
        if b & 1:
            result ^= a
        a = (a << 1) ^ (0x11d if a & 128 else 0)
        b >>= 1
    return result


@functools.lru_cache(None)
def table(s):
    return bytes(mul(s, b) for b in range(256))


@functools.lru_cache(None)
def coefficients(points, x):
    weights = []
    for i in points:
        num = den = 1
        for j in points:
            if j != i:
                num, den = mul(num, x ^ j), mul(den, i ^ j)
        check(den != 0, "non-distinct evaluation points")
        weights.append(table(den).index(num))
    return tuple(weights)


def evaluate(parts, x):
    if x in parts:
        return parts[x]
    acc = 0
    width = len(next(iter(parts.values())))
    for coeff, piece in zip(coefficients(tuple(parts), x), parts.values(), strict=True):
        check(len(piece) == width, "mixed stripe widths")
        acc ^= int.from_bytes(piece.translate(table(coeff)), "little")
    return acc.to_bytes(width, "little")


def frame(key, raw):
    packed = zlib.compress(raw, 6)
    smaller = len(packed) < len(raw)
    data = bytes([smaller]) + key.encode() + b"\0" + (packed if smaller else raw)
    return sha256(data).digest() + data


def unframe(data):
    check(len(data) > 34 and sha256(data[32:]).digest() == data[:32], "bad record digest")
    check(data[32] in (0, 1), "bad record codec")
    k, raw = data[33:].split(b"\0", 1)
    return k.decode(), zlib.decompress(raw) if data[32] else raw


def chunk(i, k, p, size, payload):
    return HEADER.pack(i, k, p, size, len(payload)) + payload


def pieces(buf):
    i = 0
    while i < len(buf):
        idx, k, p, size, n = HEADER.unpack_from(buf, i)
        if k == 0:
            check(not any(buf[i:]), "bad padding")
            break
        i += HEADER.size
        check(k in (1, 2) and n == (size+k-1)//k and i+n <= len(buf), "bad chunk")
        yield idx, k, p, size, buf[i:i+n]
        i += n


def spectrum(method, keys, edges):
    index = {key: i for i, key in enumerate(keys)}
    x = np.zeros((len(edges), len(keys)))
    for r, (a, b) in enumerate(edges):
        x[r, index[a]] = x[r, index[b]] = 1
    if method in {"frequency", "grouped", "rs3"}:
        return x.T @ x, {}
    if method == "permuted":
        x = x[:, np.random.default_rng(7071).permutation(len(keys))]
    elif method == "white":
        x = np.random.default_rng(7072).normal(size=x.shape)
    _, s, v = np.linalg.svd(x, full_matrices=False)
    power = s*s
    eff = power.sum()**2 / (power @ power)
    r = min(len(s), int(np.ceil(round(float(eff), 10))))
    # Complete any tied eigenspace. A partial degenerate basis depends on the solver.
    while r < len(s) and abs(s[r] - s[r-1]) <= 1e-10*s[0]:
        r += 1
    embedded = s[:r, None]*v[:r]
    gram = np.round(embedded.T @ embedded, 10)
    return gram, dict(participation=round(float(eff), 8), kept=r,
                      retained=round(float(power[:r].sum()/power.sum()), 8),
                      singular=[round(float(t), 9) for t in s])


def assign(method, keys, sizes, edges, cap):
    """Variable depth by marginal value per stored byte, then joint placement."""
    count = len(keys)
    stripes = method in ("rs3", "rs_svd")
    k = 2 if stripes else 1
    grouped = method in ("grouped", "depth", "permuted", "white", "rs3", "rs_svd")
    if method in ("flat", "replica"):
        gram, info = np.eye(count), {}
    else:
        gram, info = spectrum(method, keys, edges)
    w = np.diag(gram)
    cost = [HEADER.size + (n+k-1)//k for n in sizes]
    loc = [[] for _ in sizes]
    load = [0]*N
    affinity = np.zeros((count, N))

    def put(i):
        feasible = [j for j in range(N) if j not in loc[i] and load[j]+cost[i] <= cap]
        if not feasible:
            return False

        def score(j):
            distance = min((min(abs(j-b), N-abs(j-b)) for b in loc[i]), default=0)
            near = round(float(affinity[i, j]), 8) if grouped else 0
            return distance, near, -load[j], -j
        j = max(feasible, key=score)
        loc[i].append(j)
        load[j] += cost[i]
        if grouped:
            affinity[:, j] += gram[i]
        return True

    order = sorted(range(count), key=lambda i: (-w[i], -cost[i], keys[i]))
    # Start systematic. For fixed RS(3,2) avoid stranding the final parity
    # in full bins by balancing successive triples as indivisible placements.
    if method == "rs3":
        for i in sorted(order, key=lambda j: -cost[j]):
            choices = list(itertools.combinations(range(N), 3))
            pressure = sum(load)/sum(cost)
            def score(t):
                fill = sum(load[j] for j in t)
                overlap = sum(affinity[i, j] for j in t)
                return (max(load[j] for j in t) + cost[i] > cap,
                        fill // max(cost[i]*2, 1) if pressure < 2.5 else fill,
                        -overlap, fill, t)
            t = min(choices, key=score)
            for j in t:
                load[j] += cost[i]
                loc[i].append(j)
                affinity[:, j] += gram[i]
        check(max(load) <= cap, "RS3 does not fit")
    else:
        for i in order:
            for _ in range(k):
                check(put(i), "systematic placement failed")
        if method != "flat":
            # Delta P(at least k copies alive) when n -> n+1 at p=1/2.
            # k=1 gives 1/2^(n+1), k=2 gives n/2^(n+1).
            queue = []
            for i in order:
                for n in range(k, 4):
                    marginal = (1 if k == 1 else n) / 2**(n+1)
                    utility = w[i] * marginal / (1 if method == "replica" else cost[i])
                    queue.append((-utility, n, keys[i], i))
            for _, n, _, i in sorted(queue):
                if len(loc[i]) == n:
                    put(i)
    return k, loc, {**info, "load": load, "priority": [round(float(v), 8) for v in w]}


def compile_images(records, edges, method):
    check(method in ARMS, "unknown policy")
    keys = sorted(records)
    frames = [frame(k, records[k]) for k in keys]
    sizes = list(map(len, frames))
    plain = sum(sizes) + len(sizes)*HEADER.size
    cap = ((3 * plain + 2*N*4096 - 1)//(2*N*4096))*4096
    streams = [bytearray() for _ in range(N)]
    if method == "rs8":
        # Keep whole records inside each systematic stripe. If fewer than six
        # survive, stream the intact systematic records that are still useful.
        loc = [[] for _ in keys]
        for i in sorted(range(len(keys)), key=lambda a: -sizes[a]):
            j = min(range(6), key=lambda b: len(streams[b]))
            loc[i] = [j]
            streams[j].extend(chunk(i, 1, 0, sizes[i], frames[i]))
        # Explicit length prefix makes stray padding unambiguous.
        n = max(map(len, streams))
        data = {j: struct.pack(">I", len(s))+bytes(s).ljust(n, b"\0") for j, s in enumerate(streams[:6])}
        streams = [evaluate(data, j) for j in range(N)]
        info = dict(load=list(map(len, streams)))
        k = 6
    else:
        k, loc, info = assign(method, keys, sizes, edges, cap)
        for i, data in enumerate(frames):
            width = (len(data)+k-1)//k
            parts = {p: data[p*width:(p+1)*width].ljust(width, b"\0") for p in range(k)}
            for p, j in enumerate(loc[i]):
                item = data if k == 1 else evaluate(parts, p)
                streams[j].extend(chunk(i, k, p, len(data), item))
    check(list(map(len, streams)) == info["load"] and max(info["load"]) <= cap, "capacity")
    images = [BATCH.pack(k, len(s)) + bytes(s).ljust(cap, b"\0") for s in streams]
    return images, {**info, "k": k, "placements": dict(zip(keys, loc, strict=True)),
                    "frames": plain, "capacity": cap, "raw": sum(map(len, records.values()))}


def recover(images):
    """Use survivor bytes only. No reference directory, source or fitted state."""
    streams = {}
    kinds = set()
    for j, image in images.items():
        k, n = BATCH.unpack_from(image)
        check(n + BATCH.size <= len(image), "resident length")
        kinds.add(k)
        streams[j] = image[BATCH.size:BATCH.size+n]
    check(len(kinds) == 1, "inconsistent or missing cohort")
    group, = kinds
    if group == 6:
        available = dict(list(streams.items())[:6])
        out = {}
        for j in range(6):
            if j in streams or len(available) == 6:
                s = streams[j] if j in streams else evaluate(available, j)
                n, = struct.unpack_from(">I", s)
                check(n+4 <= len(s), "stripe length")
                out[j] = s[4:4+n]
        streams = out
    blocks = defaultdict(dict)
    for stream in streams.values():
        for idx, k, p, size, buf in pieces(stream):
            check(k == (1 if group == 6 else group), "mixed thresholds")
            blocks[idx, k, size][p] = buf
    entries = {}
    for (_, k, size), available in blocks.items():
        if len(available) < k:
            continue
        subset = dict(list(available.items())[:k])
        data = b"".join(evaluate(subset, x) for x in range(k))[:size]
        name, raw = unframe(data)
        check(name not in entries, "duplicate result")
        entries[name] = raw
    return entries


def write(native, path, j, payload):
    check(not path.exists() and not path.is_symlink(), "never overwrite a resident")
    # New file with the pinned native constructor. One slot and one fsync.
    with native(path, 1, 1798268400000000000, sha256(payload).digest()[:16],
                bytes(16), episodes=[], compress_codec=0) as d:
        d.put_slot(*SLOT, payload, compress=False)
        info = d.commit(note="wave7")
    st = path.stat()
    return dict(root=info["super_root_sha256"], size=st.st_size, allocated=st.st_blocks*512,
                payload=digest(payload), index=j)


def read(native, path, root):
    d, info = native.mount(path, full_audit=True)
    with d:
        check(info["full_audit"] and info["commit_id"] == root and info["n_slots"] == 1, "mount integrity")
        return d.get_slot(*SLOT)
