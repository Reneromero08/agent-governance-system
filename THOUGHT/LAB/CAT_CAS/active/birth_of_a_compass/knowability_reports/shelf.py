"""Train the same update on visited and on ideal handle histories.

FRAME: readout
OFF-FRAME: eight calls to a top-one document index accepting signed mixtures of returned vectors
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_shelf.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, does an observed direction give the next experiment new reach?
BRANCH_STATUS: OPEN
OFF_MOONSHOT: offline document search under a restricted API, no throughput or semantic relevance claim
"""
from math import isqrt
import re
import subprocess

import numpy as np
import torch
from torch import nn

from audit_graft import ROOT, digest, pack, envelope, transition, open_record

LAB = ROOT.parents[3]
REV = '34a47d50d3b255caff92cc22436baf0d2b983bb0'
C = 100000000
SCALE = 1000000
N = 192
KIND = 'compass.shelf.v1'


def git(*args):
    return subprocess.check_output(['git', *args], cwd=LAB)


def take(root, size, used):
    choices = []
    for line in git('ls-tree', '-rlz', REV, '--', root).split(b'\0'):
        if not line:
            continue
        info, name = line.split(b'\t', 1)
        mode, kind, oid, length = info.split()
        if (mode in (b'100644', b'100755') and kind == b'blob' and int(length) >= 1536
                and name.endswith((b'.md', b'.py', b'.lean'))
                and not name.endswith(b'/AGENTS.md') and b'/birth_of_a_compass/' not in name):
            choices.append((digest(b'shelf/'+name), name, oid.decode()))
    manifest, features = [], []
    for _, name, oid in sorted(choices):
        if oid in used:
            continue
        used.add(oid)
        raw = git('cat-file', 'blob', oid)[:8192]
        tokens = re.findall(rb'[a-z][a-z0-9_]+', raw.lower())
        bins = {int(digest(a+b' '+b)[:4], 16) for a, b in zip(tokens, tokens[1:])}
        value = isqrt(9999**2//len(bins)) if bins else 0
        assert len(bins)*value*value < C
        features.append((bins, value))
        manifest.append(dict(path=name.decode(), blob=oid, bins=len(bins)))
        if len(manifest) == size:
            return manifest, features
    raise ValueError(root)


def gram(features):
    # Inverted index. The independent replayer intersects the bin sets directly.
    x = np.zeros((len(features), len(features)), dtype=np.int64)
    postings = {}
    for i, (bins, _) in enumerate(features):
        for key in bins:
            postings.setdefault(key, []).append(i)
    for ids in postings.values():
        if len(ids) > 1:
            x[np.ix_(ids, ids)] += 1
    values = np.array([v for _, v in features])
    x *= values[:, None]*values[None, :]
    np.fill_diagonal(x, C)
    return x


def state(net):
    return [v.detach().tolist() for v in net.parameters()]


def network(weights=None):
    net = nn.Sequential(nn.Linear(8, 16), nn.Tanh(), nn.Linear(16, 1))
    with torch.no_grad():
        if weights is None:
            net[2].weight.zero_()
            net[2].bias.zero_()
        else:
            for p, raw in zip(net.parameters(), weights, strict=True):
                p.copy_(torch.tensor(raw))
    return net


def features(gram, seeds, histories):
    m = len(histories)
    ids = np.zeros((m, 7), dtype=np.int64)
    counts = np.zeros_like(ids, dtype=np.float64)
    last = counts.copy()
    for i, h in enumerate(histories):
        known = list(dict.fromkeys(h))
        ids[i, :] = known[0]  # Pad with a handle that has already been issued.
        ids[i, :len(known)] = known
        counts[i, :len(known)] = [h.count(t) for t in known]
        last[i, known.index(h[-1])] = 1
    s = gram[np.array(seeds)[:, None], ids]/C
    g = gram[ids[:, :, None], ids[:, None, :]]/C
    return ids, tuple(torch.from_numpy(v) for v in (s, g, counts, last))


def invoke(net, inputs):
    s, g, counts, last = inputs
    mask = counts > 0
    a = torch.zeros_like(s)
    size = (mask.sum(1, keepdim=True)/8).expand_as(s)
    hi = s.masked_fill(~mask, -2).amax(1, keepdim=True).expand_as(s)
    lo = s.masked_fill(~mask, 2).amin(1, keepdim=True).expand_as(s)
    for _ in range(4):
        current = s+torch.bmm(g, a.unsqueeze(2)).squeeze(2)
        x = torch.stack((s, current, a, counts/8, last, size, hi, lo), 2)
        a = a+0.25*net(x).squeeze(2)*mask
    return a


def analytic(arm, s, g):
    method, c = arm
    if method == 'ridge':
        return -np.linalg.solve(g+c*np.eye(len(s)), s)
    if method == 'centroid':
        return np.full(len(s), -c*max(s)/len(s))
    assert method == 'cap'
    u = np.zeros_like(s)
    cap = c*min(s)
    for _ in range(32):
        for j in range(len(s)):
            u[j] = max(0., u[j]+s[j]-g[j]@u-cap)
    return -u


def competitors():
    for name, grid in [('ridge', [0, 0.01, 0.05, 0.2, 0.5, 1]),
                       ('centroid', [0.25, 0.5, 1, 2, 4]),
                       ('cap', [0, 0.5, 0.75, 0.9, 0.95, 0.99])]:
        for c in grid:
            yield name+'_'+str(c), (name, c)


def nearest(dots, seeds):
    return np.argsort(-dots[seeds, :N], kind='stable')[:, :8].tolist()


@torch.no_grad()
def rollout(dots, seeds, policy):
    histories = [[] for i in seeds]
    actions = [[] for i in seeds]
    for turn in range(8):
        scores = dots[seeds, :N]*SCALE
        coeffs = [[] for i in seeds]
        if turn:
            ids, inputs = features(dots, seeds, histories)
            if isinstance(policy, tuple):
                a = np.zeros(ids.shape)
                for i, h in enumerate(histories):
                    k = len(set(h))
                    a[i, :k] = analytic(policy, inputs[0][i, :k].numpy(),
                                        inputs[1][i, :k, :k].numpy())
            else:
                a = invoke(policy, inputs).numpy()
            assert np.isfinite(a).all()
            u = np.rint(np.clip(a, -8, 8)*SCALE).astype(np.int64)
            scores += (u[:, None, :] @ dots[ids, :N])[:, 0, :]
            coeffs = [row[:len(set(h))].tolist() for row, h in zip(u, histories, strict=True)]
        for i, winner in enumerate(scores.argmax(1)):
            histories[i].append(int(winner))
            actions[i].append(coeffs[i])
    truth = nearest(dots, seeds)
    hits = [len(set(h).intersection(t)) for h, t in zip(histories, truth, strict=True)]
    return dict(total=sum(hits), hits=hits, repeats=sum(8-len(set(h)) for h in histories),
                histories=histories, actions=actions)


def batch(dots, seeds, histories):
    rows = [h[:j] for h in histories for j in range(1, 8)]
    sources = [i for i in seeds for _ in range(7)]
    ids, inputs = features(dots, sources, rows)
    target = [next(k for k in t if k not in h)
              for t, h in zip(nearest(dots, sources), rows, strict=True)]
    return (inputs, torch.from_numpy(dots[sources, :N]/C),
            torch.from_numpy(dots[ids, :N]/C), torch.tensor(target))


def train(dots, ideal, clock):
    torch.manual_seed(6901)
    net = network()
    optimizer = torch.optim.Adam(net.parameters(), lr=0.01)
    practice, dev = list(range(N, N+128)), list(range(N+128, N+176))
    log, best, best_score, first = [], None, -1, None
    for step in range(17):
        losses = []
        if step:
            for _ in range(8):
                optimizer.zero_grad()
                a = invoke(net, inputs)
                logits = seed_logits+torch.bmm(a.unsqueeze(1), bank).squeeze(1)
                loss = nn.functional.cross_entropy(64*logits, target)
                losses.append(float(loss.detach()))
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
        payload = dict(weights=state(net), step=step)
        raw = envelope(KIND, payload, [transition({}, payload, 'project', 0)],
                       'install before collecting practice')
        obj = open_record(raw, digest(raw), KIND)
        assert obj == payload
        with torch.no_grad():
            for p, v in zip(net.parameters(), obj['weights'], strict=True):
                p.copy_(torch.tensor(v))
        result = rollout(dots, dev, net)
        if result['total'] > best_score:
            best, best_score = obj, result['total']
        if step == 1:
            first = obj
        item = dict(dev=result['total'], dev_trace=digest(pack(result)), losses=losses,
                    packet=digest(raw), size=len(raw))
        if step < 16:
            history = nearest(dots, practice) if ideal else rollout(dots, practice, net)['histories']
            item.update(practice=digest(pack(history)), unique=sum(len(set(h)) for h in history))
            inputs, seed_logits, bank, target = batch(dots, practice, history)
        log.append(item)
        clock()
    print('teacher' if ideal else 'visited', [e['dev'] for e in log], 'selected', best['step'],
          flush=True)
    return dict(log=log, selected=best, first=first)
