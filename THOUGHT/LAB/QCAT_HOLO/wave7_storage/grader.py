"""Separate oracle. No spectral, storage or service implementation needed."""
import hashlib
from itertools import combinations
import json
import re
import struct

import numpy as np


def require(condition, why):
    if not condition:
        raise ValueError(why)


def labels(name, originals, jobs):
    """Recompute from originals. Use column vectors and scalar comparisons."""
    if name == "handoffs":
        rows = []
        for a, b, c in jobs:
            for child, parent in [(a, b), (b, c)]:
                fingerprint = hashlib.sha256(originals[parent].rstrip(b"\n")).hexdigest()
                token = (parent+"@"+fingerprint).encode()
                require(any(l.startswith(b"**Depends on** ") and token in l.split()
                            for l in originals[child].split(b"\n")), "broken dependency")
            rows.append([originals[k].decode().partition("\n")[0] for k in (a, b, c)])
        return rows
    decoded = {}
    for key, blob in originals.items():
        seed, index = map(int, re.fullmatch(r"edit(\d+)_(\d+)", key).groups())
        rng = np.random.default_rng(seed + index*10 + 1)
        q, _ = np.linalg.qr(rng.standard_normal((32, 32)))
        coords = q @ np.frombuffer(blob, dtype="<d").reshape((-1, 32)).T
        vals = [round(float(v)) for v in coords.T.flatten()]
        require(max(abs(x-y) for x, y in zip(coords.T.flatten(), vals)) < .01, "wire rounding")
        decoded[key] = [int(x) >> s & 65535 for x in vals for s in (0, 16)]
    return [[sum(u != v for u, v in zip(decoded[i], decoded[j], strict=True))
             for i, j in ((a, b), (a, c), (b, c))] for a, b, c in jobs]


def mask_list():
    runs = [("intact", ())]
    runs.extend(("two", pair) for pair in combinations(range(8), 2))
    runs.extend(("three", triple) for triple in combinations(range(8), 3))
    runs.extend(("burst", tuple(j for j in range(8) if (j-first) % 8 < 4)) for first in range(8))
    return runs


def reachable(plan, lost):
    # Check against coordinates, independently of the worker's actual reads.
    return {k for k, loc in plan["placements"].items()
            if (plan["k"] == 6 and (len(lost) <= 2 or loc[0] not in lost))
            or len(set(loc).difference(lost)) >= plan["k"]}


def coverage(plan, lost, jobs):
    live = reachable(plan, lost)
    bits = sum(1 << i for i, job in enumerate(jobs) if live.issuperset(job))
    return f"{bits:024x}", live


def grade(buf, jobs, expected, originals, plan):
    pos = 0
    rows = []
    hashes = {k: hashlib.sha256(v).hexdigest() for k, v in originals.items()}
    for group, lost in mask_list():
        length, n = struct.unpack_from(">II", buf, pos)
        end = pos + 4 + length
        start = pos
        pos += 8
        returned = json.loads(buf[pos:pos+n])
        pos += n
        seen = set()
        while pos < end:
            l, size = struct.unpack_from(">HI", buf, pos)
            pos += 6
            k = buf[pos:pos+l].decode()
            pos += l
            require(k not in seen and originals[k] == buf[pos:pos+size], "altered witness")
            seen.add(k)
            pos += size
        require(pos == end and len(returned) == len(jobs), "malformed reply")
        bits, live = coverage(plan, lost, jobs)
        claimed = sum(1 << i for i, v in enumerate(returned) if v is not None)
        require(claimed == int(bits, 16), "wrong abstention or missing evidence")
        wanted = set()
        for i, job in enumerate(jobs):
            if claimed >> i & 1:
                require(returned[i] == expected[i], "answer mismatch")
                wanted.update(job)
        require(seen == wanted, "partial certificate")
        inventory = json.dumps({k: hashes[k] for k in live}, sort_keys=True, separators=(",", ":"))
        rows.append((bits, length+4, hashlib.sha256(buf[start:end]).hexdigest(),
                     hashlib.sha256(inventory.encode()).hexdigest(), len(live)))
    host = json.loads(buf[pos:])
    require(len(host["metrics"]) == len(rows), "incomplete run")
    for r, (group, lost), (_, size, _, receipt, count) in zip(host["metrics"], mask_list(), rows):
        require(r["case"] == group and tuple(r["lost"]) == lost and r["reply"] == size
                and r["available"] == count and r["inventory"] == receipt, "incorrect inventory")
    require(rows[0][4] == len(originals), "lost source records")
    return rows, host
