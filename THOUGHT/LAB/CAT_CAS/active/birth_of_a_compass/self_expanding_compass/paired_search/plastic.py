"""Fit new native phase responses while constraining the entire old response vector.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to search for a missing joint observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite paired phase decks with constructed search priors
"""
from functools import lru_cache
from random import Random

from bridge import check, ident
from native import Aperture, torch, unit_phasors
from search_policy.editor import addresses, infer, parameter_changes
from hunter import encode_mass, factor


@lru_cache(None)
def probes():
    rng = Random(191820)
    extra = torch.tensor([rng.choice([1, -1, 1j, -1j]) for _ in range(39*32)],
                         dtype=torch.complex128).reshape(39, 2, 16)
    return torch.cat((addresses(), unit_phasors(extra)))


def output(net, length):
    z, _ = net.core(probes()[:length])
    return net.head(torch.view_as_real(z[:, -1]).reshape(length, 32)).reshape(-1)


@torch.no_grad()
def priors(weights, skills, keep, pilot):
    check(list(infer(weights, keep)) == pilot, "Parent policy changed")
    v = output(Aperture.reopen(weights), 87)
    out = [[1]*384]
    for i, skill in enumerate(skills):
        if skill["key"] is None:
            out.append(out[-1])
            continue
        block = v[48+13*i:61+13*i] / float.fromhex(skill["scale"])
        values = factor(skill["key"], encode_mass(block.tolist()))
        check(ident(values) == skill["output"], "Changed earlier proposal distribution")
        out.append(values)
    return out


def fit(old, slots, logits, key, keep, pilot):
    net = Aperture.reopen(old)
    trainable = [p for p in net.parameters() if p.requires_grad]
    n = 48+13*len(slots)
    v = output(net, n+13).detach()
    scale = max(v[:48].square().mean().sqrt().item(), 1e-3)/5
    target = v.clone()
    target[n:] = torch.tensor(logits, dtype=v.dtype)*scale
    route = []
    for _ in range(14):
        y = output(net, n+13)
        error = target-y.detach()
        loss = float(error.square().sum())
        rec = {"error": loss.hex()}
        route.append(rec)
        if error.abs().max().item() < scale*1e-11:
            break
        jac = []
        for j in range(len(y)):
            g = torch.autograd.grad(y[j], trainable, retain_graph=j+1 < len(y), allow_unused=True)
            jac.append(torch.cat([x.reshape(-1) if x is not None else torch.zeros_like(p).reshape(-1)
                                  for x, p in zip(g, trainable)]))
        mat = torch.stack(jac)
        gram = mat @ mat.T
        ridge = gram.diag().mean()*1e-11
        delta = mat.T @ torch.linalg.solve(gram+ridge*torch.eye(len(y), dtype=y.dtype), error)
        # Minimum norm step across the native weights. Accept only a decrease
        # of the joint residual. No iterate is used as a reader until checked.
        with torch.no_grad():
            prev = [p.clone() for p in trainable]
            updates = delta.split([p.numel() for p in trainable])
            for a in (1., .5, .25, .125, .0625):
                for p, before, step in zip(trainable, prev, updates):
                    p.copy_(before+a*step.reshape_as(p))
                if (target-output(net, n+13)).square().sum() < loss:
                    rec["step"] = a
                    break
            else:
                for p, before in zip(trainable, prev):
                    p.copy_(before)
                break
    new = net.export()
    residual = (output(net, n+13).detach()-target).abs().max().item()/scale
    info = dict(route=route, residual=residual.hex(), changed=parameter_changes(old, new))
    skill = dict(key=key, scale=scale.hex(), output=ident(factor(key, encode_mass(logits))))
    if residual > 1e-8:
        return None, None, info
    try:
        priors(new, slots+[skill], keep, pilot)
    except ValueError:
        return None, None, info
    return new, skill, info
