"""Distill installed measurements into a second NativeEigenCore using public .holo state.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 invent a reversible sensor and Q34 transfer the ability to build one
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite anonymous phase instruments, software only
"""
from random import Random
import sys

import torch
import torch.nn.functional as F

from geometry import export_policy, import_memory, import_policy
from ledger import HERE, check, digest, filehash, ident, pack, pins, residual, retain, span
from pointer import Pointer, codes, scores

MEMORY = "90efe0cfdfd460c952c38e267ff170b666af3ffaf1ef2be8364e21393cfc6c1a"


def basis(n, rng):
    columns = []
    while len(columns) < n:
        v = rng.randrange(1, 1 << n)
        if span(columns+[v]) > len(columns):
            columns.append(v)
    return columns


def rotate(row, columns):
    return residual(columns, [j for j in range(len(columns)) if row >> j & 1])


def examples(raw):
    episodes = import_memory(raw, MEMORY)
    # Never see a wiring table, held-out query, challenge score or the first
    # learner's weights. Each verified experiment is a positive trajectory.
    rng = Random(470711)
    rows, labels, lengths = [], [], []
    for ep in episodes:
        obs = ep["survey"]
        d = obs["lines"]
        for trial in ep["trials"]:
            if not trial["proof"]:
                continue
            word = trial["word"]
            lengths.append(len(word))
            for _ in range(16):
                frame = basis(d, rng)
                phases = [rotate(x, frame) for x in obs["response"]]
                check(not residual(phases, word), "Changed cancellation")
                path = rng.sample(word, len(word))
                for k in range(1, len(path)):
                    q = residual(phases, path[:k])
                    options = [j for j in range(len(phases)) if j not in path[:k]]
                    records = []
                    for j in options:
                        symbols = codes(q, phases[j], d)
                        records.append([symbols.count(s) for s in range(4)])
                    rows.append(records)
                    labels.append(options.index(path[k]))
    check(len(lengths) == 47, "Missing transferred instruments")
    width = max(map(len, rows))
    features = torch.zeros(len(rows), width, 4, dtype=torch.float64)
    for i, x in enumerate(rows):
        features[i, :len(x)] = torch.tensor(x, dtype=features.dtype)
    return features, torch.tensor(labels), ident([rows, labels])


def train(raw):
    features, targets, fingerprint = examples(raw)
    torch.manual_seed(41204)
    reader = Pointer()
    initial = scores(reader)
    optimizer = torch.optim.Adam(reader.parameters(), lr=.012)
    history = []
    pad = features.sum(2) == 0
    for step in range(81):
        optimizer.zero_grad()
        logits = (features @ reader.table()).masked_fill(pad, -torch.inf)
        loss = F.cross_entropy(logits, targets)
        if step % 20 == 0:
            history.append(round(loss.item(), 9))
        if step < 80:
            loss.backward()
            optimizer.step()
    return reader.eval(), dict(initial=initial, learned=scores(reader), steps=80, loss=history,
                               sensor_trials=0, examples=len(targets), training_digest=fingerprint)


def run(write=False):
    model, info = train((HERE/"retained.holo").read_bytes())
    payload = export_policy(model.export())
    check(scores(import_policy(payload, digest(payload))) == info["learned"], "Wrong student")
    retain("student.holo", payload, write)
    info["hashes"] = pins("MIXED.md", "relearn.py", "retained.holo", "recall.json",
                          "student.holo", "pointer.py", "geometry.py", "ledger.py")
    key = retain("student.json", info, write)
    print(key, {k: v for k, v in info.items() if k != "hashes"}, flush=True)


if __name__ == "__main__":
    check(sys.argv[1:] in (["record"], ["check"]), "Use record or check")
    run(sys.argv[1] == "record")
