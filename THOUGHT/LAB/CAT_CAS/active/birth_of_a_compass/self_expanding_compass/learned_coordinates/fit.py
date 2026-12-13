"""Use unlabeled prior calibration to optimize the editor for the frozen reader.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B study.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learn a reversible change of representation and Q34 transfer that rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite panels with binary phase responses, software only
"""
from collections import Counter
from copy import deepcopy
from random import Random
import sys

from labio import ROOT, HERE, check, digest, keep, pin, verify_parent
from editor import SEED, choose, freeze, initial, reload, student
from frames import independent
from geometry import import_memory
from ledger import ident
from pointer import generate, scores

import torch

ARCHIVES = {
    "retained.holo": "90efe0cfdfd460c952c38e267ff170b666af3ffaf1ef2be8364e21393cfc6c1a",
    "mixed.holo": "69fa6d4ec0c9b361589a4d74b9e49fb0c5d07b1aa9d31ad9a6813400f6af8824",
}
INPUTS = ("fit.py", "editor.py", "labio.py", "PROTOCOL.md", "../SHA256SUMS",
          "../retained.holo", "../mixed.holo", "../student.holo")


def public_only():
    result = []
    for name, key in ARCHIVES.items():
        seen = Counter()
        for ep in import_memory((HERE/name).read_bytes(), key):
            obs = ep["survey"]
            n = obs["lines"]
            if seen[n] < 8:
                result.append(dict(lines=n, response=obs["response"]))
                seen[n] += 1
        check(seen == {6: 8, 8: 8, 10: 8}, "Incomplete practice data")
    return result


def optimize(surveys, reader):
    cache = {}
    evaluations = []

    def test(model):
        table = scores(model)
        rank = edits = work = 0
        for i, obs in enumerate(surveys):
            new, result = choose(table, obs)
            key = (i, tuple(new["response"]))
            if key not in cache:
                rng = Random(6300411+i)
                drafts = [generate(reader, new, rng) for _ in range(16)]
                cache[key] = len(independent(obs, drafts))
            rank += cache[key]
            edits += len(result["trace"])
            work += result["inspected"]
        objective = 32*rank-edits
        evaluations.append(dict(table=table, rank=rank, edits=edits, reward32=objective,
                                inspected=work, weights=ident(model.export())))
        return objective, len(evaluations)-1, model

    # No access to the solver, the density control or test-time outcomes.
    population = [test(initial())]
    generator = torch.Generator().manual_seed(SEED+1)
    with torch.no_grad():
        for generation in range(12):
            pool = list(population)
            for j in range(16):
                child = deepcopy(population[j % len(population)][2])
                sigma = (0.015, 0.05, 0.13, 0.28)[(j//4+generation) % 4]
                for p in child.parameters():
                    p.add_(sigma*torch.randn(p.shape, generator=generator, dtype=p.dtype))
                pool.append(test(child))
            population = sorted(pool, key=lambda x: -x[0])[:4]
            objective, index, _ = population[0]
            print("Generation", generation+1, "winner", index, "rank",
                  evaluations[index]["rank"], "edits", evaluations[index]["edits"],
                  "reward", objective/32, flush=True)
    _, winner, model = population[0]
    return model, dict(winner=winner, evaluations=evaluations, unique_batches=len(cache),
                       drafts=len(cache)*16, sensor_shots=0, surveys=ident(surveys),
                       panels=len(surveys), reader=reader, seed=SEED)


def run(write=False):
    core = verify_parent()
    deps = pin(*INPUTS)
    model, data = optimize(public_only(), student((HERE/"student.holo").read_bytes()))
    check(deps == pin(*INPUTS) and verify_parent() == core, "Changed during training")
    raw = freeze(model)
    restored = reload(raw, digest(raw))
    check(scores(restored) == data["evaluations"][data["winner"]]["table"], "Replay")
    key = keep("editor.holo", raw, write)
    data.update(engine=core, parameters=sum(p.numel() for p in model.parameters()),
                hashes={**deps, "editor.holo": key})
    print("Fit", keep("fit.json", data, write), "Editor", key, flush=True)


if __name__ == "__main__":
    check(sys.argv[1:] in (["check"], ["record"]), "Use check or record")
    run(sys.argv[1] == "record")
