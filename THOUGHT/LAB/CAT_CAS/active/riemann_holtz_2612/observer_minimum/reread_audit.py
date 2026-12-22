"""Reconstruct pricing from full states, without the candidate or harness.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: selective_source_frontier
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error reread_audit.py
"""
from collections import Counter
from itertools import product
import json
from pathlib import Path
from random import Random

if not __debug__:
    raise RuntimeError("require assertions")
data = json.loads(Path(__file__).with_name("reread_receipt.json").read_text())
gen = (((1, 2, 3, 4, 0), (1, 0, 2, 3, 4)),
       ((1, 2, 0, 3, 4), (0, 2, 3, 4, 1)))


def states(x, control):
    # Direct formula for the mixed case. Every input coordinate is read
    # once per sweep, plus a final output pass after the trace.
    w = len(x)
    if control:
        for r in range(w+1):
            direction = range(w-1, -1, -1) if r%2 else range(w)
            values = [x[i] ^ int(i%32 == 0 and r%2) for i in direction]
            if r:
                yield values[::-1] if r%2 else values
        return
    a = list(x)
    p = tuple(range(5))
    for r in range(w):
        for i in range(w-1, -1, -1) if r%2 else range(w):
            p = tuple(p[j] for j in gen[r%2][a[i]])
            if r%2:
                a[i] ^= p[2] == 4 or (p[4] > p[3] and p[1] != 1)
            else:
                a[i] ^= p[3] == 0 or (p[0] > p[1] and p[2] != 2)
        yield a


def expected(x, control):
    w = len(x)
    starts = range(0, w, 8)
    n = len(starts)
    lengths = [min(w-i, 8) for i in starts]
    bits = [0]*n
    addresses = set()
    metrics = Counter()
    drift = [0]*n
    for r, a in enumerate(states(x, control)):
        for j in reversed(range(n)) if r%2 else range(n):
            i = starts[j]
            size = lengths[j]
            delta = [x[k]^a[k] for k in range(i, i+size)]
            same = len(set(delta)) == 1
            if same:
                metrics["packs"] += 1
                metrics["rebuild"] += size
                addresses.update(range(i, i+size))
                drift[j] ^= x[i]
            else:
                metrics["raw"] += 1
            if r:
                if bits[j] == 2:
                    # A one-bit tail is always compact.
                    metrics["to_raw"] += int(not same)
                else:
                    metrics["to_compact"] += int(same)
                    length = size if same else 1+delta.index(1-delta[0])
                    addresses.update(range(i, i+length))
                    metrics["tests"] += length
                    if not same:
                        metrics["failed_tests"] += length
            bits[j] = 2 if same else size+1
            metrics["peak"] = max(metrics["peak"], sum(bits))
        metrics["row_bits_sum"] += sum(bits)
        metrics["rows_smaller"] += int(sum(bits) < w)
    extra = metrics["rebuild"] + metrics["tests"]
    metrics.update(rereads=extra, reads=w+extra, reread_addresses=len(addresses),
                   repair_events=metrics["packs"], gates=w*w, borrowed=n, cases=1,
                   clean=metrics["peak"]+8*(w+n).bit_length()+62,
                   raw_clean=w+6*w.bit_length()+22)
    return metrics, int(any(drift))


def main():
    for r in data["identity"]:
        s = r["s"]
        assert r["cases"] == 2**(12-s)
        assert r["extra_reads"] == 5*(6-s)
        assert r["omitted_faults"] == 64*(2**(6-s)-1)
    for r in data["exhaustive"]:
        w = r['w']
        result = Counter()
        for x in product(range(2), repeat=w):
            prices, fail = expected(x, False)
            prices["repair_bad_bank"] = fail
            result.update(prices)
        for key in ('cases', 'gates', 'packs', 'raw', 'reads', 'rereads',
                    'to_raw', 'to_compact', 'repair_bad_bank'):
            assert r[key] == result[key]*(1 << ((w+7)//8))
    rng = Random(22123017)
    assert len(data["held"]) == 40
    for i, row in enumerate(data["held"]):
        w = 8 << (i//8)
        assert (w, i%8) == (row["w"], row["case"])
        x = tuple(rng.randrange(2) for _ in range(w))
        for _ in range(w//8):
            rng.randrange(2)
        for kind in ("actual", "mixed"):
            pred, _ = expected(x, kind == "mixed")
            assert pred == Counter(row[kind]), (w, i, kind, pred, row[kind])
        assert row["mixed"]["reads"] == w*(w+1)
    print("PASS identity counts, full-state pricing, repair fault and 80 held traces")


if __name__ == "__main__":
    main()
