"""Blind generation for the mixed panels. Only calibration and the two policy packets enter.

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

from geometry import import_memory, import_policy
from ledger import check, decode, pack
from pointer import Pointer, algebra, generate, scores
from reader import POLICY_PIN

STUDENT = "fdaffb67435ace3af83959720c2fd2461dbe7f94d442e0d537bbca33c4aeb3f3"
CAP = 8


def make(data):
    episodes = import_memory(data["survey"].encode(), data["pin"])
    model = import_policy(data["student"].encode(), STUDENT)
    old = import_policy(data["old"].encode(), POLICY_PIN)
    torch.manual_seed(41204)
    tables = dict(student=scores(model), initial=scores(Pointer().eval()), original=scores(old),
                  erased=scores(model, True), overlap=[0, 0, 0, 1], distance=[0, -1, -1, 0])
    plans = {k: [] for k in (*tables, "algebra")}
    for i, ep in enumerate(episodes):
        check(not ep["trials"], "Unexpected outcomes at generation")
        obs = ep["survey"]
        for name, table in tables.items():
            rng = Random(803300+i)
            plans[name].append([generate(table, obs, rng) for _ in range(CAP)])
        plans["algebra"].append(algebra(obs)[:CAP])
    return dict(tables=tables, plans=plans)


if __name__ == "__main__":
    sys.stdout.buffer.write(pack(make(decode(sys.stdin.buffer.read()))))
