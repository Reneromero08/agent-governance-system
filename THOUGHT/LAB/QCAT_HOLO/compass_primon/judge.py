"""Independent measurement sources. Only the frozen tree can request a response."""

from collections import Counter
from functools import reduce
from operator import xor
from random import Random


COPIES = 4096


def spin_read(v, setting, rng, work):
    j, k, sign = setting
    # An axis outcome is +1 with probability (2+v[axis])/4.
    plus = 0
    for _ in range(COPIES):
        axis, sense = (j, 1) if j == k or not rng.getrandbits(1) else (k, sign)
        plus += rng.randrange(4) < 2 + sense*v[axis]
    work["copies"] += COPIES
    work["axis_switch_draws"] += COPIES if j != k else 0
    # Convert measured polarization to a quarter-grid integer by exact rounding.
    q, rem = divmod(8*plus, COPIES)
    q += int(2*rem > COPIES or (2*rem == COPIES and q % 2))
    return q - 4, plus


def calibrate(settings, token, work):
    observed = []
    for i, setting in enumerate(settings):
        axis = [0, 0, 0]
        axis[setting[0]] = 2
        for j, sample in enumerate(([0, 0, 0], axis)):
            rng = Random(f"{token}/ref/{i}/{j}")
            grid, raw = spin_read(sample, setting, rng, work)
            expected = 0 if not j else (4 if setting[0] == setting[1] else 2)
            if grid != expected:
                raise ValueError("reference failed")
            observed.append(raw)
            work["references"] += 1
    return observed


def prime_read(v, p, work):
    # Independent of the public form enumerator. p is unramified here.
    a, b, w = v
    x = sum((i*i + a) % p == 0 for i in range(p))
    y = sum((i*i + b) % p == 0 for i in range(p))
    work["residue_checks"] += 2*p
    return w*x + (4-w)*y


def parity(data):
    return bytes(reduce(xor, col) for col in zip(*data, strict=True))


def stripe(seed, lost, work):
    rng = Random(seed)
    payload = [rng.randbytes(64) for _ in range(5)]
    reference = payload + [parity(payload)]
    live = [None if i in lost else data for i, data in enumerate(reference)]
    work["fixture_payload_bytes"] += 320
    work["fixture_parity_bytes"] += 64
    absent = [i for i in range(5) if live[i] is None]
    if not absent:
        recoverable = True
    elif len(absent) == 1 and live[5] is not None:
        rebuilt = parity([chunk for chunk in live if chunk is not None])
        if rebuilt != payload[absent[0]]:
            raise AssertionError("reconstruction failed")
        work["reconstructed_bytes"] += 64
        recoverable = True
    else:
        # Change a hidden payload. Compensate on another lost slot if parity is live.
        alternate = payload.copy()
        for i in absent[:1 if live[5] is None else 2]:
            alternate[i] = bytes([payload[i][0] ^ 1]) + payload[i][1:]
        other = alternate + [parity(alternate)]
        if alternate == payload or any(c is not None and c != other[i] for i, c in enumerate(live)):
            raise AssertionError("missing ambiguity witness")
        work["ambiguity_witnesses"] += 1
        recoverable = False
    return int(recoverable), live, reference


def evaluate(domain, catalog, tree, token):
    counts = Counter()
    worlds, settings = catalog["states"], catalog["settings"]
    order = list(range(len(worlds)))
    Random(token + "/order").shuffle(order)
    refs = calibrate(settings, token, counts) if domain == "spin" else []
    records = []
    for index in order:
        world, node, receipt = worlds[index], tree, []
        setup = f"{token}/{index}"
        if domain == "storage":
            truth, live, ref = stripe(setup, world, counts)
        elif domain == "prime":
            truth = int(world[2] != 4)
        else:
            truth = int(sum(x*x for x in world) == 4)
        if truth ^ catalog["flip"] != catalog["public"]["actions"][index]:
            raise AssertionError("inconsistent declaration")
        while "probe" in node:
            address = node["probe"]
            if len(receipt) >= 6 or address in (r[0] for r in receipt):
                raise AssertionError("repeated or excess request")
            key = settings[address]
            raw = None
            if domain == "spin":
                bin_id, raw = spin_read(world, key, Random(f"{setup}/shot/{address}"), counts)
            elif domain == "prime":
                bin_id = prime_read(world, key, counts)
            else:
                counts["requested_bytes"] += 64
                if live[key] is not None:
                    counts["live_bytes"] += 64
                    counts["reference_bytes"] += 64
                bin_id = int(live[key] is not None and live[key] == ref[key])
            if bin_id != catalog["public"]["rows"][index][address]:
                raise ValueError("unpredicted or incorrectly binned reading")
            distribution = node["forecast"]
            if str(bin_id) not in distribution:
                raise ValueError("forecast assigned zero weight")
            modal = min(int(k) for k, n in distribution.items() if n == max(distribution.values()))
            counts["modal_hits"] += int(modal == bin_id)
            counts["probes"] += 1
            receipt.append([address, bin_id, raw])
            node = node["then"][str(bin_id)]
        counts["max_reads"] = max(counts["max_reads"], len(receipt))
        records.append([index, receipt, node["answer"]])
    counts["paid"] = counts["probes"] + counts["references"]
    return dict(records=records, counts=dict(counts), calibration=refs)
