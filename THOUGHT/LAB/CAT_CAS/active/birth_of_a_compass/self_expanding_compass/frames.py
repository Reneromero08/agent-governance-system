"""Use the measured relation to detect an underpowered set of proposed instruments.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 invent a reversible sensor and Q34 transfer the ability to build one
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite anonymous phase instruments, software only
"""
from random import Random
import sys

import torch

from challenge_reader import CAP, STUDENT
from geometry import import_memory, import_policy
from ledger import check, decode, ident, legal, pack, residual, span
from pointer import Pointer, algebra, generate, scores
from reader import POLICY_PIN


def sparse(obs):
    # A column is the pattern of buttons affected by one loan perturbation.
    # Consider the entire span. The code receives no wiring or old basis.
    phases = obs["response"]
    columns = [sum(((value >> k) & 1) << i for i, value in enumerate(phases))
               for k in range(obs["lines"])]
    space = {0}
    for col in columns:
        space |= {c ^ col for c in space}
    basis = []
    r = span(columns)
    for col in sorted(space-{0}, key=lambda v: (v.bit_count(), v)):
        if span(basis+[col]) > len(basis):
            basis.append(col)
            if len(basis) == r:
                break
    check(r == len(basis) == span(basis+columns), "Lost a loan coordinate")
    reduced = [sum(((c >> i) & 1) << j for j, c in enumerate(basis))
               for i in range(len(phases))]
    return dict(lines=r, response=reduced, public=obs["public"]), len(space)-1


def independent(obs, drafts):
    kept, pivots = [], []
    for word in drafts:
        v = legal(word, len(obs["response"]))
        if not residual(obs["response"], word) and span(pivots+[v]) > len(pivots):
            kept.append(word)
            pivots.append(v)
    return kept


def search(table, index, obs, adaptive=True):
    capacity = len(obs["response"])-span(obs["response"])
    first_rng = Random(3175000+index)
    first = [generate(table, obs, first_rng) for _ in range(16)]
    initial = len(independent(obs, first))
    alarm = initial < capacity
    if adaptive and alarm:
        next_frame, work = sparse(obs)
    else:
        next_frame, work = obs, 0
    second_rng = Random(3275000+index)
    second = [generate(table, next_frame, second_rng) for _ in range(16)]
    for w in second:
        check(bool(residual(obs["response"], w)) == bool(residual(next_frame["response"], w)),
              "Representation changed a cancellation")
    candidates = independent(obs, first+second)
    # Reserve exactly the same upper bound on physical experiments.
    queue = list(candidates)
    for w in first+second:
        if len(queue) >= CAP:
            break
        if w not in queue:
            queue.append(w)
    check(len(queue) >= min(capacity, len(candidates), CAP), "Missed a draft")
    return queue[:CAP], dict(capacity=capacity, alarm=alarm, enumerated=work, initial=initial,
                             combined=len(candidates), drafts=ident(first+second),
                             second_frame=ident(next_frame["response"]))


def propose(data):
    episodes = import_memory(data["survey"].encode(), data["pin"])
    model = import_policy(data["student"].encode(), STUDENT)
    torch.manual_seed(41204)
    init = Pointer().eval()
    tables = dict(student=scores(model))
    if data["compare"]:
        old = import_policy(data["old"].encode(), POLICY_PIN)
        tables.update(fixed=tables["student"], initial=scores(init), original=scores(old),
                      erased=scores(model, True), overlap=[0, 0, 0, 1], distance=[0, -1, -1, 0])
    result = {}
    for name, table in tables.items():
        result[name] = [search(table, i, ep["survey"], name != "fixed") for i, ep in enumerate(episodes)]
    if data["compare"]:
        result["algebra"] = [[algebra(ep["survey"])[:CAP], {}] for ep in episodes]
    return dict(proposals=result, tables=tables)


if __name__ == "__main__":
    sys.stdout.buffer.write(pack(propose(decode(sys.stdin.buffer.read()))))
