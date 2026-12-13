"""Apply learned edit rules to the inherited core while preserving old phase responses.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to change a measurement from failed attempts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite three-variable phase decks and learned edit proposals
"""
from functools import lru_cache
from math import exp
from random import Random

import numpy as np

from anchor import check, ident
from edits import LENGTH
from wave_readout import (Aperture, encode, inspect, readout, signs, stimulus, torch,
                          unit_phasors)
from search_policy.editor import parameter_changes

UNIT = 2**-15


@lru_cache(None)
def context():
    rng = Random(791833)
    z = torch.tensor([rng.choice([1, -1, 1j, -1j]) for _ in range(3*LENGTH*32)],
                     dtype=torch.complex128)
    return torch.cat((stimulus(0), unit_phasors(z.view(-1, 2, 16))))


@torch.no_grad()
def legacy(weights):
    output = readout(Aperture.reopen(weights), stimulus(0))
    return signs(output[87:]), np.argsort(np.abs(output[87:].numpy()), kind="stable")


@torch.no_grad()
def extract(origin, weights, journal):
    if not journal:
        return [np.zeros(LENGTH, dtype=np.int32)]
    prompts = context()[855:]
    v = readout(Aperture.reopen(weights), prompts)
    base = readout(Aperture.reopen(origin), prompts)
    offsets = ((v-base)/UNIT).reshape(3, LENGTH)
    rules = [np.zeros(LENGTH, dtype=np.int32)]
    for i, entry in enumerate(journal):
        if entry["retained"]:
            block = offsets[i]
            check(torch.isfinite(block).all() and (block-block.round()).abs().max().item() < .01
                  and block.abs().max().item() < 1.01, "Invalid update output")
            program = block.round().to(torch.int32).numpy().copy()
        else:
            program = rules[-1].copy()
        check(ident(program.tolist()) == entry["emission"], "Reopened program drift")
        rules.append(program)
    return rules


def fit(ancestor, before, journal, goal, layers):
    outputs = extract(ancestor, before, journal)[1:]+[goal]
    net = Aperture.reopen(before)
    fixed = Aperture.reopen(ancestor)
    inputs = context()
    needed = len(outputs)*LENGTH
    active = list(range(87))+list(range(855, 855+needed))
    with torch.no_grad():
        target = readout(fixed, inputs[active])
        target[87:] += UNIT*torch.tensor(np.concatenate(outputs), dtype=torch.double)
        # Preserve the side of old half-integer rounding boundaries.
        ref = readout(fixed, inputs[:87])
        target[:87] = ref
        for i, layer in enumerate(layers):
            scale = float.fromhex(layer["scale"])
            for j in range(48+13*i, 61+13*i):
                value = 10000*exp(float(ref[j]/scale))
                if abs(value-round(value)) > .4999999:
                    target[j] += 2e-10 if value < round(value) else -2e-10
    params = [p for p in net.parameters() if p.requires_grad]
    feedback = []
    for _ in range(8):
        response = readout(net, inputs[active])
        error = target-response.detach()
        feedback.append(float(error.abs().max()).hex())
        if error.abs().max().item() < 3e-12:
            break
        # Differentiate small batches of addresses. This bounds the
        # differentiation workspace without weakening any constraint.
        blocks = []
        for start in range(0, len(active), 32):
            values = readout(net, inputs[active[start:start+32]])
            jac = []
            for j in range(len(values)):
                grad = torch.autograd.grad(values[j], params, retain_graph=j+1 < len(values),
                                           allow_unused=True)
                jac.append(torch.cat([g.flatten() if g is not None else torch.zeros_like(p).flatten()
                                      for p, g in zip(params, grad)]))
            blocks.append(torch.stack(jac))
        mat = torch.cat(blocks)
        gram = mat @ mat.T
        ridge = 1e-12*gram.diag().mean()
        delta = mat.T @ torch.linalg.solve(gram+ridge*torch.eye(len(target), dtype=gram.dtype), error)
        with torch.no_grad():
            for p, d in zip(params, delta.split([p.numel() for p in params])):
                p.add_(d.view_as(p))
    new = net.export()
    return new, dict(residuals=feedback, active=len(active), changes=parameter_changes(before, new),
                     differentiation_rows=len(active)*(len(feedback)-1),
                     coefficients=int(np.count_nonzero(goal)))


def verify(parent, state, weights):
    summary, tables = inspect(state, weights, 0)
    check(summary["tables"] == parent["summary"]["tables"] and
          summary["prior"] == parent["summary"]["prior"] and summary["score"] == [128, 0],
          "Lost earlier observation")
    return ident(encode(tables))
