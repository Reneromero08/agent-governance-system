"""A learned next-button rule on anonymous, measured perturbation responses.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 invent a reversible sensor and Q34 transfer the ability to build one
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite anonymous phase instruments, software only
"""
from itertools import product
from random import Random

import torch
from torch import nn

from ledger import LAB, WIDTH, add_reading, cells, check, filehash, ident, residual, span
from EIGEN_HOLO.eigen_buddy.core.engine import NativeEigenCore
from EIGEN_HOLO.eigen_buddy.core.phase import unit_phasors

CORE = LAB/"EIGEN_HOLO/eigen_buddy/core"
SOURCE = {k: filehash(CORE/(k+".py")) for k in ("engine", "attention", "phase", "curvature")}
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)


def codes(prefix, button, lines):
    # Each anonymous loan line contributes a pair of phase responses.
    return [(a << 1) | b for a, b in zip(
        [(prefix >> k) & 1 for k in range(lines)],
        [(button >> k) & 1 for k in range(lines)], strict=True)]


class Pointer(nn.Module):
    def __init__(self):
        super().__init__()
        self.core = NativeEigenCore(d=8, heads=2, layers=1)
        self.out = nn.Linear(16, 1, bias=False)
        self.double()

    def table(self, erase=False):
        # Four possible local inputs. Compute them once per inference pass.
        # Only the native core can combine the two different token positions.
        z = torch.zeros(4, 3, 8, dtype=torch.complex128)
        z[:, 0, 0] = z[:, 1, 1] = z[:, 2, 2] = 1
        for row, (prefix, candidate) in enumerate(product((1, -1), repeat=2)):
            z[row, 0, 3] = prefix*1j
            z[row, 1, 4] = candidate
        if erase:
            z = z.abs().to(z.dtype)
        values, _ = self.core(unit_phasors(z))
        return self.out(torch.view_as_real(values[:, -1]).reshape(4, -1)).flatten()

    def export(self):
        return {k: t.detach().numpy().astype("<f8").tobytes().hex()
                for k, t in self.state_dict().items()}

    @classmethod
    def load(cls, weights):
        import numpy as np
        model = cls().eval()
        state = model.state_dict()
        check(weights.keys() == state.keys(), "Unknown learned field")
        for k, tensor in state.items():
            blob = bytes.fromhex(weights[k])
            check(len(blob) == tensor.numel()*8, "Weight size")
            t = torch.from_numpy(np.frombuffer(blob, dtype="<f8").copy()).view(tensor.shape)
            check(torch.isfinite(t).all(), "Non-finite learned field")
            tensor.copy_(t)
        check(model.export() == weights, "Weight encoding")
        return model


def fit(examples):
    # Positive trajectories come solely from the reader's own experiments.
    lessons = {1: [], 2: []}
    used = 0
    for obs, word, reading in examples:
        public = obs["public"]
        if reading is None or cells(add_reading(public, reading)) == cells(public):
            continue
        used += 1
        m = obs["response"]
        for t in lessons:
            remaining = [b for b in range(len(m)) if b not in word[:t]]
            prefix = residual(m, word[:t])
            rows = [codes(prefix, m[b], obs["lines"]) for b in remaining]
            lessons[t].append((rows, remaining.index(word[t])))
    check(used > 0, "No self-generated demonstration")
    data = [(torch.tensor(x), torch.tensor(y)) for x, y in
            (zip(*v, strict=True) for v in lessons.values())]
    torch.manual_seed(41204)
    model = Pointer()
    opt = torch.optim.Adam(model.parameters(), lr=.012)
    history = []
    for step in range(81):
        opt.zero_grad()
        values = model.table()
        loss = sum(nn.functional.cross_entropy(values[x].sum(-1), y) for x, y in data)/2
        if step % 20 == 0:
            history.append(round(loss.item(), 9))
        if step < 80:
            loss.backward()
            opt.step()
    return model.eval(), dict(positive=used, trajectories=len(examples), loss=history,
                              training_digest=ident(examples))


def scores(model, erase=False):
    with torch.no_grad():
        return [round(x, 9) for x in model.table(erase).tolist()]


def generate(table, observation, rng):
    # Autoregressive decoding. No edge list, path finder or look-ahead.
    # The calibration identity is a supplied stop criterion.
    phases = observation["response"]
    choices = list(range(len(phases)))
    word = []
    current = 0
    while choices and len(word) < WIDTH:
        rng.shuffle(choices)
        def score(i):
            return round(sum(table[k] for k in codes(current, phases[i], observation["lines"])), 7)
        i = max(choices, key=score)
        word.append(i)
        choices.remove(i)
        current ^= phases[i]
        if current == 0:
            break
    return word


def algebra(observation):
    # Separate control. Find a binary nullspace basis by elimination.
    pivots, kernel = {}, []
    for i, row in enumerate(observation["response"]):
        path = 1 << i
        while row:
            j = row.bit_length()
            if j not in pivots:
                pivots[j] = (row, path)
                break
            v, p = pivots[j]
            row, path = row ^ v, path ^ p
        if not row:
            kernel.append(path)
    space = [0]
    for path in kernel:
        space += [w ^ path for w in space]
    chosen = []
    for q in sorted(space[1:], key=lambda w: (w.bit_count(), w)):
        if q.bit_count() <= WIDTH and span(chosen+[q]) > len(chosen):
            chosen.append(q)
    return [[j for j in range(q.bit_length()) if q & (1 << j)] for q in chosen]
