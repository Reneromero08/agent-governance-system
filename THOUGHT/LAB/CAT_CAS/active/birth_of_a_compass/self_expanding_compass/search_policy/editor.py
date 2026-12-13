"""Edit inherited native parameters in memory, check the previous truth table on every proposal.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover search policies by editing inherited weights
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated finite paid support queries
"""
from functools import lru_cache
from random import Random

from lineage import check, ident
from native import Aperture, torch
from EIGEN_HOLO.eigen_buddy.core.phase import unit_phasors

SEEDS = range(93000, 93005)
ROUNDS = 80
STEPS = 48


@lru_cache(None)
def addresses():
    # The first 16 queries are exactly the parent's Walsh input. Two
    # sets of fixed phase addresses share the original core and scalar readout.
    z = torch.ones(48, 2, 16, dtype=torch.complex128)
    rng = Random(618221)
    for k in range(16):
        for j in range(16):
            z[k, 0, j] = (-1j if (k & j).bit_count() % 2 else 1j)
    for k in range(16, 48):
        for t in range(2):
            for j in range(16):
                z[k, t, j] = rng.choice((1, -1, 1j, -1j))
    return unit_phasors(z)


def forward(model):
    z, _ = model.core(addresses())
    values = torch.view_as_real(z[:, -1]).reshape(48, 32)
    return model.head(values).reshape(3, 16)


def mask(logits):
    return sum(1 << j for j, v in enumerate(logits.tolist()) if v > 0)


def decode_policy(logits):
    check(torch.isfinite(logits).all(), "Nonfinite output")
    values = logits[2].tolist()
    return mask(logits[1]), sorted(range(16), key=lambda j: (-values[j], j))


@torch.no_grad()
def infer(weights, keep):
    net = Aperture.reopen(weights)
    values = forward(net)
    check(mask(values[0]) == net.emit() == keep, "Lost inherited combination law")
    return decode_policy(values)


def parameter_changes(before, after):
    a, b = (dict(Aperture.reopen(w).named_parameters()) for w in (before, after))
    return {k: int((a[k] != b[k]).sum()) for k in a}


def estimate(counts):
    return sum((slow > fast) << j for j, (fast, slow) in enumerate(counts))


def search_order(start, counts, seed, trial, uniform=False):
    # No target permutation. Change parts of the network's proposal,
    # keeping a change only after taking the resulting actions.
    rng = Random(seed)
    price = estimate(counts)
    order = start[1].copy()
    score = trial.score((price, order))
    trace = []
    for step in range(ROUNDS):
        candidate = order.copy()
        i, j = rng.sample(range(16), 2)
        kind = rng.randrange(3)
        if uniform:
            rng.shuffle(candidate)
        elif kind == 0:
            candidate[i], candidate[j] = candidate[j], candidate[i]
        elif kind == 1:
            candidate.insert(j, candidate.pop(i))
        else:
            i, j = sorted((i, j))
            candidate[i:j+1] = reversed(candidate[i:j+1])
        fitness = trial.score((price, candidate))
        improved = fitness > score
        trace.append([candidate, fitness, improved])
        if improved:
            order, score = candidate, fitness
    return (price, order), dict(score=score, trace=ident(trace),
                                improvements=[(k, p, s) for k, (p, s, ok) in enumerate(trace) if ok])


def groups(params):
    return {
        "routing": [i for i, k in enumerate(params) if any("attn."+a in k for a in ("q", "k"))],
        "value": [i for i, k in enumerate(params) if "attn.v" in k],
        "mix": [i for i, k in enumerate(params) if "attn.o" in k],
        "head": [i for i, k in enumerate(params) if k.startswith("head.")],
        "full": list(range(len(params))),
    }


def fit(initial, keep, target, validation, adaptive=True):
    net = Aperture.reopen(initial)
    tensors = dict(net.named_parameters())
    params = list(tensors.values())
    choices = groups(tensors)
    check(all(choices.values()), "Unknown native architecture")
    old = forward(net)[0].detach()
    scale = max(old.abs().mean().item(), .01)
    # The only targets are self-observed prices and the order discovered
    # by the actor's own search. Magnitude and syntax are generic.
    label = torch.tensor([1. if target[0] >> k & 1 else -1. for k in range(16)],
                         dtype=torch.double)
    ranks = torch.tensor([(7.5-target[1].index(k))/5 for k in range(16)], dtype=torch.double)

    def loss(values):
        prior, charges, urgency = values
        return (((prior-old)/scale).square().mean() +
                (charges/scale-label).square().mean() +
                (urgency/scale-ranks).square().mean())

    cache = {}
    champion, trace = None, []
    rejected = 0
    for t in range(STEPS+1):
        net.zero_grad(set_to_none=True)
        logits = forward(net)
        check(mask(logits[0]) == keep, "Unverified transition")
        current = decode_policy(logits.detach())
        key = ident(current)
        if key not in cache:
            cache[key] = validation.score(current)
        paid = cache[key]
        obj = loss(logits)
        rec = dict(step=t, policy=current, score=paid, loss=float(obj.detach()).hex())
        trace.append(rec)
        if champion is None or paid > champion["score"]:
            champion = dict(step=t, score=paid, weights=net.export(), policy=current)
        if t == STEPS:
            break
        obj.backward()
        with torch.no_grad():
            saved = [p.detach().clone() for p in params]
            updates = []
            for p in params:
                g = p.grad if p.grad is not None else torch.zeros_like(p)
                updates.append(g / (g.square().mean().sqrt()+1e-12))
            def assign(block, size):
                for i, p in enumerate(params):
                    p.copy_(saved[i])
                    if i in choices[block]:
                        p.add_(updates[i], alpha=-size)
            best = (obj.item(), "hold", 0.)
            trials = []
            for which in (choices if adaptive else ["full"]):
                for step in (.012, .004, .001, .00025):
                    assign(which, step)
                    candidate = forward(net)
                    ok = mask(candidate[0]) == keep
                    rejected += int(not ok)
                    cost = loss(candidate).item()
                    trials.append([which, step, ok, cost.hex()])
                    if ok and cost < best[0]:
                        best = cost, which, step
            rec.update(block=best[1], rate=best[2], proposals=ident(trials),
                       vetoed=sum(not x[2] for x in trials))
            if best[1] == "hold":
                for i, p in enumerate(params):
                    p.copy_(saved[i])
                break
            assign(best[1], best[2])
    check(infer(champion["weights"], keep) == champion["policy"], "Changed checkpoint")
    return champion, dict(trajectory=trace, rejected=rejected, evaluated=len(cache),
                          selected=champion["step"], changes=parameter_changes(initial, champion["weights"]))
