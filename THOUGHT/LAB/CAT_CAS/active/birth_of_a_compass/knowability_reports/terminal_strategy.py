"""Train from terminal identification alone. No Lab data or teacher imports.

FRAME: readout
OFF-FRAME: diagnosing an anonymous measurement on a finite dispatcher
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_strategy.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learning question choice from terminal feedback on unrelated tables
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim
"""
from copy import deepcopy
from hashlib import sha256
import json
import sys

import torch
from torch import nn


class Chooser(nn.Module):
    def __init__(self):
        super().__init__()
        self.cell = nn.Sequential(nn.Linear(2, 8), nn.Tanh())
        self.head = nn.Sequential(nn.Linear(10, 24), nn.Tanh(), nn.Linear(24, 1))

    def embed(self, table):
        raw = table * 2 - 1
        context = raw.mean(-1, keepdim=True).expand_as(raw)
        return self.cell(torch.stack((raw, context), -1))

    def forward(self, features, surviving, fees, funds):
        weights = surviving.to(features.dtype)
        weights = weights / weights.sum(-1, keepdim=True)
        pooled = torch.einsum('br,brqh->bqh', weights, features)
        extras = torch.stack((fees / 3, funds[:, None].expand_as(fees) / 6), -1)
        return self.head(torch.cat((pooled, extras), -1)).squeeze(-1)


def play(model, table, target, fees, budget, noise):
    b, n, m = table.shape
    alive = torch.ones((b, n), dtype=torch.bool)
    asked = torch.zeros((b, m), dtype=torch.bool)
    funds = torch.full((b,), budget)
    row = torch.arange(b)
    features = model.embed(table)
    logp, path = 0, []
    for shock in noise:
        legal = ~asked & (fees <= funds[:, None])
        active = legal.any(1) & (alive.sum(1) > 1)
        score = model(features, alive, fees, funds).masked_fill(~legal, -1e9)
        action = (score.detach() + shock).argmax(1)
        path.append(torch.where(active, action, -1))
        logp = logp + active * score.log_softmax(1)[row, action]
        answer = table[row, target, action]
        matches = table[row, :, action] == answer[:, None]
        alive = alive & (matches | ~active[:, None])
        asked[row, action] = True
        funds -= active * fees[row, action]
    success = (alive.sum(1) == 1).float()
    trace = torch.stack(path, 1).to(torch.int8).numpy().tobytes()
    return logp, success, sha256(trace).hexdigest()


class Adam:
    def __init__(self, model):
        self.state = [(p, torch.zeros_like(p), torch.zeros_like(p)) for p in model.parameters()]

    def update(self, t, logp, reward):
        loss = -(logp * (reward - reward.mean())).mean()
        assert torch.isfinite(loss)
        loss.backward()
        with torch.no_grad():
            for p, u, v in self.state:
                u.mul_(.9).add_(p.grad, alpha=.1)
                v.mul_(.999).addcmul_(p.grad, p.grad, value=.001)
                p.addcdiv_(u / (1-.9**t), (v / (1-.999**t)).sqrt()+1e-8, value=-.01)
                p.grad = None
                assert torch.isfinite(p).all()


def bits(v):
    return ''.join(str(x) for x in v.int().tolist())


def weights(model):
    return {k: v.tolist() for k, v in model.state_dict().items()}


def train(seed, updates, b):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed + 10000)
    live = Chooser()
    initial = weights(live)
    sham = deepcopy(live)
    a, c = Adam(live), Adam(sham)
    logs = []
    for i in range(updates):
        bias = torch.rand(b, 1, 12, generator=rng)
        table = (torch.rand(b, 8, 12, generator=rng) < bias).float()
        target = torch.randint(8, (b,), generator=rng)
        budget = 5 if i % 2 else 3
        fees = (torch.randint(1, 4, (b, 12), generator=rng) if i % 2 else
                torch.ones((b, 12), dtype=torch.long))
        noise = -torch.rand(budget, b, 12, generator=rng).clamp_min(1e-12).log().neg().log()
        lp, result, trace = play(live, table, target, fees, budget, noise)
        sp, actual, control = play(sham, table, target, fees, budget, noise)
        shifted = result.roll(1)
        a.update(i+1, lp, result)
        c.update(i+1, sp, shifted)
        logs.append([bits(result), bits(actual), bits(shifted), trace, control])
    return dict(seed=seed, initial=initial, live=weights(live), yoked=weights(sham)), logs


if __name__ == '__main__':
    assert __debug__
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = json.loads(sys.stdin.read())
    for seed in cfg['seeds']:
        pair = train(seed, cfg['updates'], cfg['batch'])
        print(json.dumps(pair, separators=(',', ':'), allow_nan=False), flush=True)
