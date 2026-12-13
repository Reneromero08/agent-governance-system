"""Learn the advantage of a column edit over keeping its current target.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B follow.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learn a reversible change of representation and Q34 transfer that rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite panels with binary phase responses, software only
"""
from copy import deepcopy
from random import Random
import sys

from labio import HERE, ROOT, check, digest, keep, pin, verify_parent
from editor import SEED, choose, freeze, initial, reload, student
from fit import public_only
from frames import independent
from ledger import ident
from pointer import generate, scores

import torch

SOURCES = ("relative.py", "RELATIVE.md", "PROTOCOL.md", "labio.py", "editor.py", "fit.py",
           "fit.json", "../SHA256SUMS", "../mixed.holo", "../retained.holo", "../student.holo")


def advantage(raw):
    return [0.0, round(raw[1]-raw[0], 9), 0.0, round(raw[3]-raw[2], 9)]


def perturb_output(model, generator):
    # Capture the actual embedding at the frozen reader interface. Rows
    # are (target 0, donor 0), (0,1), (1,0), (1,1). D maps head weights
    # to the two contrasts. No action labels are supplied.
    observed = []
    handle = model.out.register_forward_pre_hook(lambda _, args: observed.append(args[0]))
    try:
        old = model.table()
    finally:
        handle.remove()
    z, = observed
    d = z[1::2]-z[::2]
    contrast = old[1::2]-old[::2]
    noise = torch.randn(2, dtype=z.dtype, generator=generator)*contrast.norm()
    q, r = torch.linalg.qr(d.T, mode="reduced")
    step = q @ torch.linalg.solve(r.T, noise)
    model.out.weight[0].add_(step)
    new = model.table()
    check(torch.allclose(new[1::2]-new[::2], contrast+noise, atol=1e-9, rtol=1e-8),
          "Failed to realize the proposed contrast perturbation")


@torch.no_grad()
def fit(surveys, reader, decorrelate):
    batch = {}
    observations = []

    def evaluate(model):
        raw = scores(model)
        table = advantage(raw)
        edits = rank = work = 0
        for i, obs in enumerate(surveys):
            out, log = choose(table, obs)
            k = (i, tuple(out["response"]))
            if k not in batch:
                rng = Random(6300411+i)
                words = [generate(reader, out, rng) for _ in range(16)]
                batch[k] = len(independent(obs, words))
            rank += batch[k]
            edits += len(log["trace"])
            work += log["inspected"]
        reward = 32*rank-edits
        observations.append(dict(raw=raw, rank=rank, reward32=reward, edits=edits, inspected=work,
                                 weights=ident(model.export())))
        return reward, len(observations)-1, model

    population = [evaluate(initial())]
    generator = torch.Generator().manual_seed(SEED+1)
    perturbations = torch.Generator().manual_seed(SEED+2)
    for generation in range(12):
        pool = list(population)
        for j in range(16):
            candidate = deepcopy(population[j % len(population)][2])
            sigma = (0.015, 0.05, 0.13, 0.28)[(j//4+generation) % 4]
            for p in candidate.parameters():
                p.add_(sigma*torch.randn(p.shape, generator=generator, dtype=p.dtype))
            if decorrelate:
                perturb_output(candidate, perturbations)
            pool.append(evaluate(candidate))
        population = sorted(pool, key=lambda x: -x[0])[:4]
        _, idx, _ = population[0]
        if generation % 3 == 2:
            print("Generation", generation+1, idx, observations[idx]["rank"],
                  observations[idx]["edits"], flush=True)
    _, winner, champion = population[0]
    return champion, dict(evaluations=observations, winner=winner, table=advantage(scores(champion)),
                          edited_exploration=decorrelate, drafts=16*len(batch), sensor_shots=0)


def run(write=False):
    core = verify_parent()
    before = pin(*SOURCES)
    surveys = public_only()
    reader = student((HERE/"student.holo").read_bytes())
    results = {}
    for method in ("relative", "decorrelated"):
        model, info = fit(surveys, reader, method == "decorrelated")
        raw = freeze(model)
        check(scores(reload(raw, digest(raw))) == info["evaluations"][info["winner"]]["raw"],
              "Changed across export")
        info["editor"] = keep(method+".holo", raw, write)
        results[method] = info
        print(method, info["table"], info["editor"], flush=True)
    check(before == pin(*SOURCES) and core == verify_parent(), "Changed sources")
    results.update(reader=reader, surveys=ident(surveys), engine=core,
                   hashes={**before, **pin("relative.holo", "decorrelated.holo")})
    print("Relative training", keep("relative_fit.json", results, write), flush=True)


if __name__ == "__main__":
    check(sys.argv[1:] in (["record"], ["check"]), "Use record or check")
    run(sys.argv[1] == "record")
