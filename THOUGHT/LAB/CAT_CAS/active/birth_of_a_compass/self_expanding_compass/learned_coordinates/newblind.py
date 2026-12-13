"""Use a silent-donor reference and compare the two independently frozen fits.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B follow.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learn a reversible change of representation and Q34 transfer that rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite panels with binary phase responses, software only
"""
from random import Random
import sys

from labio import check, decode
from blind import EDITOR, METHODS, plan
from challenge_reader import CAP
from editor import choose, initial, reload, student, transform
from frames import independent
from geometry import import_memory
from ledger import ident, pack, span
from pointer import generate, scores
from relative import advantage

EXTRA = ("relative", "absolute")
ARMS = METHODS+EXTRA
RELATIVE = "7e14cf639a641fda749a7460a298c5273bc6cd9ac28227430ee35e96f3269b32"
DECORRELATED = "1779a18d132975eae6330d131d9e326e59c86dd7d0a570cfb4f256c523cb5903"


def additional(obs, stream, reader, first, table):
    edited, log = choose(table, obs)
    rng = Random(3275000+stream)
    second = [generate(reader, edited, rng) for _ in range(16)]
    drafts = first+second
    stable = independent(obs, drafts)
    queue = list(stable)
    for word in drafts:
        if len(queue) >= CAP:
            break
        if word not in queue:
            queue.append(word)
    return dict(**log, enumerated=0, initial=len(independent(obs, first)), combined=len(stable),
                capacity=len(obs["response"])-span(obs["response"]), queue=queue[:CAP],
                frame=ident(edited["response"]), drafts=ident(drafts), generated=len(drafts))


def propose(data):
    check(set(data) == {"survey", "pin", "reader", "absolute", "relative", "main", "streams"},
          "Extra worker input")
    episodes = import_memory(data["survey"].encode(), data["pin"])
    check(all(not e["trials"] for e in episodes), "Nonempty survey")
    reader = student(data["reader"].encode())
    model = reload(data["main"].encode(), DECORRELATED)
    tables = dict(learned=advantage(scores(model)), initial=advantage(scores(initial())),
                  erased=advantage(scores(model, True)), local=[0, -1, 0, 1],
                  relative=advantage(scores(reload(data["relative"].encode(), RELATIVE))),
                  absolute=scores(reload(data["absolute"].encode(), EDITOR)))
    plans = []
    for ep, stream in zip(episodes, data["streams"], strict=True):
        obs = ep["survey"]
        variants = plan(obs, stream, reader, tables)
        rng = Random(3175000+stream)
        first = [generate(reader, obs, rng) for _ in range(16)]
        for m in EXTRA:
            variants[m] = additional(obs, stream, reader, first, tables[m])
        plans.append(variants)
    return dict(plans=plans, reader=reader, tables=tables)


if __name__ == "__main__":
    sys.stdout.buffer.write(pack(propose(decode(sys.stdin.buffer.read()))))
