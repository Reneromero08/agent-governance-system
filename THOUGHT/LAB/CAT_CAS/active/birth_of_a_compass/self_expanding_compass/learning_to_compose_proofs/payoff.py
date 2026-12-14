"""Fit a reversible EIGEN_BUDDY policy from the downstream value of a query.

FRAME: bridge
CONSTRUCTION INPUTS: Reader 37, anonymized practice rows and verified single-query rewards
VERIFICATION INPUTS: fixed journal, byte comparison and a reward permutation control
CARRIER: catalytic_tape
REPRO: python -B payoff.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to choose and combine evidence for transferable constraints
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite program synthesis, binary shifts and two held-out laws

Frozen comparison. Use make(name,i) for i=100..131 for each of shift5,
graph and clock, with no cross-panel updates. Each arm may inspect the
same pool and skip previously certified keys. Rank once, break ties in
interleaved order. Sum independently verified rejections of 48 future
candidates at 1, 4 and 12 certificate requests per panel. Compare to
interleaving, ascending support, fitted support means (global fallback),
untrained and permuted payoffs. Report additions and inference separately.
This tests allocation of verification requests, not equal total work.
"""
from itertools import zip_longest
from random import Random
import sys

from relations import shifts, need
from program import propose, decode
from evaluate_ops import MODEL, frozen
from installation import recover, unseal, seal, source, undo, torch, rights, locked, ident

LIMITS = (1, 4, 12)
NAMES = ("shift5", "graph", "clock")
TEST = range(100, 132)
ARMS = ("interleaved", "sparse", "means", "parent", "permuted", "reward")
STEPS = 60


def pool(offers, q, code):
    recipe = decode(code)[1][-1] // 2
    generators = (propose(gs, q, recipe) for gs in offers)
    return list(dict.fromkeys(item[0] for batch in zip_longest(*generators)
                              for item in batch if item is not None))


def anonymous(row):
    names = {0: 0}
    return tuple(names.setdefault(x, len(names)) for x in row)


def practice(code):
    data = []
    for m in range(2, 5):
        for i in range(24):
            panel = shifts(m, 380000 + 100*m + i)
            for row in pool(panel.offers, panel.q, code):
                tag, _ = panel.cert(row)
                reward = 0 if tag is None else panel.bill({tag})
                data.append((anonymous(row), reward))
    return data


def embeddings():
    g = torch.Generator().manual_seed(380501)
    angle = torch.rand((23, 28), generator=g, dtype=torch.double) * (2*torch.pi)
    return torch.polar(torch.ones_like(angle), angle)


def batch(keys):
    return embeddings()[torch.tensor([key+(22,) for key in keys])]


def response(net, tokens):
    state = net.core(tokens)[0][:, -1]
    return net.head(torch.view_as_real(state).reshape(-1, 56)).flatten()


def fit(parent, data, permute):
    net = recover(parent.export())
    free = rights(net)
    params = list(net.parameters())
    masks = free.split([p.numel() for p in params])

    def writable():
        return torch.cat([p.detach().flatten() for p in params])[free]

    old = writable()
    journal = old.numpy().astype("<f8").tobytes().hex()
    labels = [y for _, y in data]
    if permute:
        Random(380502).shuffle(labels)
    # Multiplicities preserve the full objective even when rewards differ.
    groups = {}
    for (x, _), y in zip(data, labels, strict=True):
        groups.setdefault(x, []).append(y)
    keys = sorted(groups, key=lambda x: (len(x), x))
    batches = [batch([x for x in keys if len(x)==n]) for n in (3, 4, 5)]
    ix = {x: j for j, x in enumerate(keys)}
    address = torch.tensor([ix[x] for x, _ in data])
    target = torch.tensor(labels, dtype=torch.double)/48
    optimizer = torch.optim.Adam(params, lr=0.02, foreach=False)
    losses = []
    for step in range(STEPS+1):
        optimizer.zero_grad(set_to_none=True)
        predictions = torch.cat([response(net, z) for z in batches])
        loss = (predictions[address]-target).square().mean()
        losses.append(loss.item().hex())
        if step == STEPS:
            break
        loss.backward()
        for p, mask in zip(params, masks, strict=True):
            if p.grad is not None:
                p.grad.mul_(mask.view_as(p))
        optimizer.step()
    changed = int((writable()!=old).sum())
    need(0 < changed <= len(old) == 896 and locked(parent)==locked(net), "weight rights")
    need(undo(net, journal).export()==parent.export(), "rollback")
    need(float.fromhex(losses[-1]) < float.fromhex(losses[0]), "no practice gain")
    print("permuted" if permute else "reward", len(keys), "patterns", changed, "weights",
          "MSE", float.fromhex(losses[0]), float.fromhex(losses[-1]), flush=True)
    return dict(weights=net.export(), journal=journal, changed=changed, labels=ident(labels),
                loss=losses, patterns=len(keys))


def train(mode):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    code = frozen()
    parent = recover(unseal("reader37.holo", MODEL)["weights"])
    data = practice(code)
    means = {}
    for key, y in data:
        for k in ("any", str(sum(bool(v) for v in key))):
            total, count = means.get(k, (0, 0))
            means[k] = [total+y, count+1]
    print("practice", len(data), means, flush=True)
    runs = {arm: fit(parent, data, arm=="permuted") for arm in ("reward", "permuted")}
    need(parent.export()==unseal("reader37.holo", MODEL)["weights"], "parent changed")
    return seal("payoff.holo", mode, dict(parent=MODEL, code=code, runs=runs, means=means,
                data=ident(data), samples=len(data), sources=source("payoff.py", "unseen.py",
                "program.py", "relations.py", "evaluate_ops.py", "installation.py")))


if __name__ == "__main__":
    need(sys.argv[1:] in (["record"], ["check"]), "record or check")
    train(sys.argv[1])
