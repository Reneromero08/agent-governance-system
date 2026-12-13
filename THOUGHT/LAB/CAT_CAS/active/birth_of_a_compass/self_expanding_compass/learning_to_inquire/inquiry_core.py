"""Generate and store an active learning policy in inherited native phase responses.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover what to measure to learn a new decision rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite public calibration laws and reversible four-frame software decks
"""
from functools import lru_cache
from itertools import product
from random import Random

from inquiry_base import (FIRST, FILES, KIND, ancestor, certificate, check, digest, hashes,
                          ident, open_record, restart, wrap)
from native_updates import (Aperture, context, extract, parameter_changes, readout, torch,
                            unit_phasors, verify)

BASE = (1, 0, 0, 0)
WORDS = tuple(product((-1, 0, 1), (-1, 0, 1), (-1, 0, 1), (-1, 0, 1, 2)))
ORBITS = tuple(product((1, 2), repeat=4))
WIDTH = 4+len(ORBITS)
UNIT = 2**-17


def encode(policy, patterns):
    check(tuple(policy) in WORDS and all(tuple(t) in ORBITS for t in patterns), "Unknown primitive")
    return list(policy)+[int(o in patterns) for o in ORBITS]


def unpack(code):
    check(len(code) == WIDTH and tuple(code[:4]) in WORDS and
          set(code[4:]) <= {0, 1}, "Illegal readout")
    return tuple(code[:4]), tuple(s for s, active in zip(ORBITS, code[4:]) if active)


@lru_cache(None)
def bank():
    rng = Random(314702)
    z = torch.tensor([rng.choice((1, -1, 1j, -1j)) for _ in range((3*WIDTH+len(WORDS))*32)],
                     dtype=torch.complex128)
    return unit_phasors(z.view(-1, 2, 16))


@torch.no_grad()
def priority(weights):
    return readout(Aperture.reopen(weights), bank()[3*WIDTH:]).tolist()


@lru_cache(None)
def origin(raw):
    obj, rules, _, _ = restart(raw, FIRST)
    parent, old = ancestor(obj["source"].encode())
    return obj, rules, parent, old


@torch.no_grad()
def recall(raw, weights, events):
    obj, rules, parent, old = origin(raw)
    verify(parent, old, weights)
    prior = extract(parent["weights"], weights, obj["journal"])
    check(all((u == v).all() for u, v in zip(prior, rules, strict=True)), "Lost earlier votes")
    codes = [encode(BASE, ())]
    if events:
        prompt = bank()[:WIDTH*len(events)]
        x = readout(Aperture.reopen(weights), prompt)
        before = readout(Aperture.reopen(obj["weights"]), prompt)
        delta = (x-before)/UNIT
        check(torch.isfinite(delta).all() and (delta-delta.round()).abs().max().item() < .005,
              "Unstable native code")
        for event, code in zip(events, delta.round().int().reshape(-1, WIDTH).tolist(), strict=True):
            check(event["emission"] == ident(code), "Mismatched policy")
            unpack(code)
            codes.append(code)
    return codes


def reopen(raw, pin):
    check(digest(raw) == pin, "Invalid external pin")
    if pin == FIRST:
        prev, _, _, _ = origin(raw)
        obj = dict(source=raw.decode(), events=[], weights=prev["weights"],
                   runtime=hashes(*FILES), proof=certificate(),
                   scope="Private contexts and exact signed totals on four two-bit frames")
    else:
        obj = open_record(raw, pin, KIND)
        check(wrap(KIND, obj) == raw and obj["runtime"] == hashes(*FILES) and
              obj["proof"] == certificate(), "Changed interpreter")
        check(1 <= len(obj["events"]) <= 3 and
              ident(obj["weights"]) == obj["events"][-1]["weights"], "Detached neural state")
    return obj, recall(obj["source"].encode(), obj["weights"], obj["events"])


def write_policy(raw, before, events, next_code):
    # Pin the 87 original outputs and all 432 learned edit coordinates.
    # The three 256-bit masks are checked for exact recovery on admission.
    anchor = origin(raw)[0]["weights"]
    programs = recall(raw, before, events)[1:]+[next_code]
    net = Aperture.reopen(before)
    with torch.no_grad():
        base = context()
        prompts = torch.cat([base[:87], base[855:], bank()[:WIDTH*len(programs)]])
        goal = readout(Aperture.reopen(anchor), prompts)
        goal[519:] += UNIT*torch.tensor(programs, dtype=torch.double).flatten()
    params = [p for p in net.parameters() if p.requires_grad]
    errors, count = [], 0
    for _ in range(7):
        with torch.no_grad():
            error = goal-readout(net, prompts)
            worst = error.abs().max().item()
            errors.append(worst.hex())
        if worst < 3e-12:
            break
        blocks = []
        for start in range(0, len(prompts), 32):
            response = readout(net, prompts[start:start+32])
            rows = []
            for j in range(len(response)):
                grad = torch.autograd.grad(response[j], params, retain_graph=j+1 < len(response),
                                           allow_unused=True)
                rows.append(torch.cat([(torch.zeros_like(p) if g is None else g).flatten()
                                       for p, g in zip(params, grad, strict=True)]))
            blocks.append(torch.stack(rows))
        mat = torch.cat(blocks)
        count += len(mat)
        gram = mat @ mat.T
        stabilized = gram+1e-12*gram.diag().mean()*torch.eye(len(gram), dtype=gram.dtype)
        direction = mat.T @ torch.linalg.solve(stabilized, error)
        with torch.no_grad():
            for p, step in zip(params, direction.split([p.numel() for p in params]), strict=True):
                p.add_(step.view_as(p))
    after = net.export()
    return after, dict(residuals=errors, derivatives=count, changes=parameter_changes(before, after))
