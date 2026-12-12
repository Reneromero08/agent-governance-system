"""Acquire paired Compass measurements from two pinned sensor descriptions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B -m CAT_CAS.tools.check_compass_generation

Only the passive, two-read protocol is supported. No historical Python modules,
policy choices, or previously measured counts enter the acquisition loop.
"""
from collections import Counter
from dataclasses import dataclass
from functools import reduce
from hashlib import sha256
from itertools import combinations
from operator import xor

import numpy as np

from .compass_beliefs import vote
from .compass_measurements import COMPASS, disk, parse
from .compass_replay import encode


TEMPLATES = {
    COMPASS / "coordinate_invention/records.jsonl":
        "10909be18a5e11a5f5a1e3d1739dec12821e6202dbfe8e3f2c133cfe7659fb0a",
    COMPASS / "language_growth/records.jsonl":
        "89cb61427f3f8cf3ac028d6fc135304bc88c5c727f71b60dbb8d7c712c5ebbce",
}
SENSORS = 96
STRIDE = 10_000
REPEATS = 256
rng = np.random.default_rng


def _templates(read):
    inputs = []
    for path, digest in TEMPLATES.items():
        raw = read(path)
        if sha256(raw).hexdigest() != digest:
            raise ValueError(f"Changed Compass template: {path}")
        rows = list(map(parse, raw.splitlines()))
        if [r["index"] for r in rows] != list(range(SENSORS)):
            raise ValueError(f"Invalid sensor order: {path}")
        inputs.append(rows)
    return zip(*inputs, strict=True)


def _phase_receipt():
    """Exercise the common 16-state phase setup for one sensor."""
    x, loan = np.indices((16, 16))
    phase = (2 * ((loan[..., None] >> np.arange(4)) & 1)).astype(np.uint8)
    meter = np.zeros_like(phase)

    def snapshot():
        return x.tobytes() + phase.tobytes() + meter.tobytes()

    before = snapshot()
    phase ^= 2
    meter ^= phase
    if not np.array_equal((meter >> 1) @ np.array([1, 2, 4, 8]), loan ^ 15):
        raise ValueError("Missing phase disturbance")
    meter ^= phase
    phase ^= 2
    after = snapshot()
    if before != after:
        raise ValueError("Phase setup drift")

    # Six pair readings for each state, repeated for all four borrowed phases.
    pre, post = sha256(), sha256()
    for state in range(16):
        pairs = [((state >> a) ^ (state >> b)) & 1 for a, b in combinations(range(4), 2)]
        for dirty in range(4):
            tape = bytearray([state] + [dirty] * 6 + [1] * 6)
            start = bytes(tape)
            for j, bit in enumerate(pairs, 1):
                tape[j + 6] = (tape[j + 6] + tape[j]) % 4
                tape[j] = (tape[j] + 1 - 2 * bit) % 4
                tape[j + 6] = (tape[j + 6] - tape[j]) % 4
            if list(tape[7:]) != [2 * bit for bit in pairs]:
                raise ValueError("Borrowed phase leaked")
            for j, bit in reversed(list(enumerate(pairs, 1))):
                tape[j + 6] = (tape[j + 6] + tape[j]) % 4
                tape[j] = (tape[j] - 1 + 2 * bit) % 4
                tape[j + 6] = (tape[j + 6] - tape[j]) % 4
            if tape != start:
                raise ValueError("Phase pair drift")
            pre.update(start)
            post.update(tape)
    original = dict(logical=dict(evaluation=16), phase_trials=64,
                    pre=pre.hexdigest(), post=post.hexdigest())
    return dict(phase_rows=x.size, pre=sha256(before).hexdigest(),
                post=sha256(after).hexdigest(), original=original)


def _first_sign(info):
    """Recover the selected start's sign on the unique 1/25 drift axis."""
    seed, axis = info["seed"], info["axis"]
    transform = rng(seed + 4)
    if transform.permutation(4)[axis] != 0:
        raise ValueError("Unexpected drift rate")
    inverted = int(transform.choice([-1, 1], size=4)[axis] < 0)
    draw = rng(seed)
    odd = [m for m in range(16) if m.bit_count() % 2]
    while True:
        masks = draw.choice(odd, size=4, replace=False).tolist()
        if all(any((x & m).bit_count() % 2 for m in masks) for x in range(1, 16)):
            return ((info["start"][0] & masks[0]).bit_count() % 2) ^ inverted


def _bits(value):
    return np.unpackbits(np.frombuffer(value.to_bytes(32, "little"), np.uint8), bitorder="little")


class _Source:
    def __init__(self, info, archive, seed, reserved=None):
        self.seed = seed
        self.reserved = reserved
        channel = info["partition"][info["handle"]]
        size = len(info["partition"])
        low, high = (rng(info["seed"] + k).integers(2, size=size, dtype=np.uint8)[channel]
                     for k in (70, 50))
        phase = int(low | (high << 1))
        self.start = bytes((phase, phase, phase ^ 1))
        self.banks = bytearray(self.start)
        self.first = _first_sign(info)
        frozen = info["devices"]["stress"]
        old, support = int(archive["old"], 16), int(info["full"]["support"], 16)
        native = archive["native"]
        if (not info["valid"] or not frozen["complete"] or frozen["passed"]
                or (old ^ int(frozen["table"], 16)) & support or len(native) != 64
                or set(native) != {j for j in range(256) if not (support >> j & 1)}):
            raise ValueError("Incompatible sensor templates")
        self.initial = sum(((old >> x) & 1) << j for j, x in enumerate(native))
        if (self.initial.bit_count() != 32
                or reduce(xor, (j for j in range(64) if self.initial >> j & 1), 0)):
            raise ValueError("Unbalanced sensor")
        change = int(info["truth"][2], 16) ^ old
        if change not in (0, (1 << 256) - 1):
            raise ValueError("Inconsistent sensor orientation")
        self.read = _bits(old)
        self.starts = np.repeat(np.asarray(native, dtype=np.uint8), REPEATS)
        self.sign = self.read ^ int(bool(change))
        self.pool = np.stack([np.flatnonzero(_bits(support) & (self.sign == y)).astype(np.uint8)
                              for y in (0, 1)])
        if self.pool.shape != (2, 96):
            raise ValueError("Unbalanced emission pools")
        self.used, self.offsets = set(), set()
        self.loan = self._draw(61)
        self.pre, self.post, self.observed, self.events = (sha256() for _ in range(4))
        self.reads = self.packet_bytes = 0

    def _draw(self, offset):
        if self.reserved is not None and self.seed + offset in self.reserved:
            raise ValueError("Overlapping draws across acquisitions")
        if offset in self.used or not 0 <= offset < STRIDE:
            raise ValueError(f"Repeated or out-of-range draw: {self.seed}+{offset}")
        self.used.add(offset)
        return rng(self.seed + offset)

    def _passive(self, offset):
        # Keep the complete four-axis RNG schedule, including the unused start.
        n = 2 * self.starts.size
        drift = self._draw(offset + 1)
        first = drift.permutation(2 * n) % 2 == 0
        raw = np.full(2 * n, self.first, dtype=np.uint8)
        for _ in range(4):
            raw ^= drift.random((2 * n, 4))[:, 0] < 1 / 25
        raw = raw[first]
        latent = self._draw(offset + 2).integers(32, size=(n // 2, 2), dtype=np.uint8)
        self.offsets.update((offset + 1, offset + 2))
        latent[:, 0] &= 1
        latent[:, 1] = (latent[:, 1] < 2) ^ latent[:, 0]
        # All commands are zero. The receiver reads the high phase bit.
        outcome = raw ^ latent.ravel() ^ (self.banks[0] >> 1)
        self.events.update(latent.tobytes())
        self.events.update(raw.tobytes())
        self.events.update((48 + 8 * outcome).tobytes())  # ASCII trace of 0/8
        self.reads += n
        return outcome

    def _read(self, values):
        loan = self.loan.integers(256, size=values.shape, dtype=np.uint8)
        meter = np.zeros_like(loan)
        before = loan.tobytes()
        loan ^= values
        meter ^= loan
        loan ^= values
        meter ^= loan
        observed = meter.copy()
        meter ^= loan
        loan ^= values
        meter ^= loan
        loan ^= values
        if meter.any() or loan.tobytes() != before or not np.array_equal(observed, values):
            raise ValueError("Packet restoration failed")
        self.pre.update(before)
        self.post.update(loan.tobytes())
        self.observed.update(observed.tobytes())
        self.packet_bytes += observed.nbytes
        return observed

    def sample(self, position):
        offset = 100 + 10 * position
        y = self._passive(offset)
        sign = self.sign[self.starts] ^ y[::2] ^ y[1::2]
        index = self._draw(offset + 3).integers(96, size=sign.shape)
        reference = self._read(self.pool[sign, index])
        opposite = self._read(self.pool[sign ^ 1, index])
        a, b = self.read[reference], self.read[opposite]
        if not (a ^ b).all():
            raise ValueError("Unpaired emissions")
        flip = self.read[self.starts]
        return tuple((bits ^ flip).reshape(64, REPEATS).sum(axis=1).tolist() for bits in (a, b))

    def receipt(self, phase):
        if self.start != self.banks or self.pre.digest() != self.post.digest():
            raise ValueError("Unrestored sensor")
        return dict(seed=self.seed, phase=phase, streams=sorted(self.used), offsets=sorted(self.offsets),
                    before=sha256(self.start).hexdigest(), after=sha256(self.banks).hexdigest(),
                    pre=self.pre.hexdigest(), post=self.post.hexdigest(), reads=self.reads,
                    packet_bytes=self.packet_bytes, toggles=0, events=self.events.hexdigest(),
                    observations=self.observed.hexdigest())


@dataclass(frozen=True)
class Batch:
    blocks: dict
    totals: dict
    receipts: list

    @property
    def digest(self):
        return sha256(encode(self.receipts)).hexdigest()

    def rows(self):
        for block in self.blocks.values():
            yield from block


def generate(streams, seed, build, *, read=disk, used_keys=None):
    """Build evaluator rows via build(stream, sensor, initial, zero, one).

    Position in the ordered stream list selects the random draws. Use a fresh
    seed window of SENSORS * STRIDE for each independent acquisition. Pass
    the same used_keys set across splits to reject reuse across acquisitions.
    """
    ids = tuple(streams)
    if (not ids or len(ids) > (STRIDE - 100) // 10 or len(set(ids)) != len(ids)
            or any(type(s) is not int or s < 0 for s in ids) or type(seed) is not int or seed < 0):
        raise ValueError("Invalid streams or seed window")
    blocks = {s: [] for s in ids}
    receipts, totals, used = [], Counter(), set()
    for i, pair in enumerate(_templates(read)):
        phase = _phase_receipt()
        src = _Source(*pair, seed + STRIDE * i, used_keys)
        for position, s in enumerate(ids):
            zero, one = src.sample(position)
            if len(zero) != 64 or any(a + b != REPEATS for a, b in zip(zero, one, strict=True)):
                raise ValueError(f"Pairing failed at {(s, i)}")
            votes = list(map(vote, zero))
            totals["ambiguous"] += votes.count(None)
            totals["incorrect"] += votes.count(1)
            if totals["ambiguous"] or totals["incorrect"]:
                raise ValueError(f"Invalid paired votes at {(s, i)}")
            blocks[s].append(build(s, i, src.initial, zero, one))
        log = src.receipt(phase)
        keys = {log["seed"] + k for k in log["streams"]}
        if len(keys) != 1 + 3 * len(ids) or not used.isdisjoint(keys):
            raise ValueError("Overlapping draws")
        used.update(keys)
        receipts.append(log)
        totals["rows"] += phase["phase_rows"]
        for k in ("reads", "packet_bytes", "toggles"):
            totals[k] += log[k]
    if used_keys is not None:
        used_keys.update(used)
    return Batch(blocks, dict(**totals, keys=len(used)), receipts)
