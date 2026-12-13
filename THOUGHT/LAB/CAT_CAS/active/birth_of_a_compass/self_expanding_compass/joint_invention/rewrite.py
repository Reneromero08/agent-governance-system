"""Constrain the inherited core only where failed table entries or protected outputs require it.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, construct a joint phase observation from measured ambiguities
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible two-frame software decks with exact histograms
"""
from math import exp

from base_joint import LAST, PIN, check, hashes, ident, keep, load, mode
from wave_readout import (Aperture, atlas, encode, inspect, readout, signs, stimulus, torch)
from search_policy.editor import parameter_changes
from receipt import restore

DRAFT = "71b17aaca87662ae2f5bc47c376e0c767190ffcd5b1b082a2027ee7b93c19137"
INPUTS = ("draft.json", "rewrite.py", "../paired_search/receipt.py", "../search_policy/editor.py")


def solve(net, inputs, changed, layers):
    with torch.no_grad():
        initial = readout(net, inputs)
        # Some exp-coded proposal masses are within one ulp of
        # a half-integer. Preserve the original 87-address rounding
        # side by moving only these targets slightly into their bins.
        prior = readout(net, inputs[:87])
        protected = prior.clone()
        for i, layer in enumerate(layers):
            scale = float.fromhex(layer["scale"])
            for j in range(48+13*i, 61+13*i):
                value = 10000*exp(float(prior[j]/scale))
                if abs(value-round(value)) > .4999999:
                    protected[j] += 2e-10 if value < round(value) else -2e-10
        goal = 2*(initial[87:] >= 0).double()-1
        goal[changed] *= -1
    group = set(changed)
    params = [p for p in net.parameters() if p.requires_grad]
    track = []
    for step in range(40):
        with torch.no_grad():
            out = readout(net, inputs)
            drift = float((out[:87]-protected).abs().max())
            margin = out[87:]*goal
            violations = torch.nonzero(margin < 1e-7).flatten().tolist()
            track.append(dict(active=sorted(group), drift=drift.hex(),
                              wrong=violations, margin=float(margin.min()).hex()))
            if not violations and drift < 1e-11:
                return track
            group.update(violations)
        active = sorted(group)
        loc = [*range(87), *[87+j for j in active]]
        reference = torch.cat((protected, .025*goal[active]))
        y = readout(net, inputs[loc])
        error = reference-y.detach()
        jac = []
        for j in range(len(y)):
            grad = torch.autograd.grad(y[j], params, retain_graph=j+1 < len(y), allow_unused=True)
            jac.append(torch.cat([g.flatten() if g is not None else torch.zeros_like(p).flatten()
                                  for g, p in zip(grad, params)]))
        mat = torch.stack(jac)
        gram = mat @ mat.T
        ridge = gram.diag().mean()*1e-12
        delta = mat.T @ torch.linalg.solve(gram+ridge*torch.eye(len(y), dtype=y.dtype), error)
        with torch.no_grad():
            saved = [p.clone() for p in params]
            updates = delta.split([p.numel() for p in params])
            for size in (1., .5, .25, .125, .0625):
                for p, old, d in zip(params, saved, updates):
                    p.copy_(old+size*d.view_as(p))
                if (reference-readout(net, inputs[loc])).square().sum() < error.square().sum():
                    track[-1]["scale"] = size
                    break
            else:
                raise ValueError("Could not improve the retained constraints")
    raise ValueError("Native projection incomplete")


def run(write):
    before = hashes(*INPUTS)
    draft = load("draft.json", DRAFT)
    prior = (LAST/"generation3.holo").read_bytes()
    state, ranking = restore(prior, PIN)
    bank = len(draft["proposals"])-1
    plan = draft["proposals"][bank]
    check(plan["score"] == [128, 0] and draft["trigger"], "Incomplete search")
    weights = state["weights"]
    net = Aperture.reopen(weights)
    inputs = stimulus(bank)
    target = signs(readout(net, inputs)[87:])
    target.flat[plan["flips"]] *= -1
    check(ident(encode(target)) == plan["tables"], "Wrong proposal")
    steps = solve(net, inputs, plan["flips"], state["layers"])
    learned = net.export()
    summary, actual = inspect(state, learned, bank)
    check(summary["prior"] == ident(ranking) and (actual == target).all() and len(atlas(actual)[0]) == 256,
          "Reopened tables drifted")
    changes = parameter_changes(weights, learned)
    result = dict(hashes=before, inherited=PIN, start=ident(weights), weights=learned,
                  trajectory=steps, changes=changes, output=summary)
    check(hashes(*INPUTS) == before, "Changed producer")
    print("Native", summary, len(steps), sum(changes.values()), keep("rewrite.json", result, write))


if __name__ == "__main__":
    run(mode())
