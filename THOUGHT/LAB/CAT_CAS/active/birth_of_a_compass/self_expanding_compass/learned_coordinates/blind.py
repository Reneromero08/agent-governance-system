"""Generate all interventions and draft queues from anonymous public measurements only.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B study.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learn a reversible change of representation and Q34 transfer that rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous finite panels with binary phase responses, software only
"""
from random import Random
import sys

from labio import check, decode
from editor import columns, choose, conjugate, initial, reload, student, transform
from challenge_reader import CAP
from frames import independent, sparse
from geometry import import_memory
from ledger import ident, pack, residual, span
from pointer import algebra, generate, scores

EDITOR = "9de8abf4a7f9be915dca4e59df4ec2d5095a235d4884676a98b009182992082f"
METHODS = ("learned", "fixed", "initial", "conjugate", "erased", "local", "full", "algebra")


def plan(obs, stream, reader, tables):
    # Use the same two random streams across methods and paired presentations.
    first_rng = Random(3175000+stream)
    first = [generate(reader, obs, first_rng) for _ in range(16)]
    rank = len(independent(obs, first))
    capacity = len(obs["response"])-span(obs["response"])
    result = {}
    for method in METHODS:
        log = dict(trace=[], inspected=0, reason=method)
        enumerated = 0
        if method in tables:
            edited, log = choose(tables[method], obs)
            check(transform(obs, log["trace"]) == edited, "Unreplayable action")
        elif method == "conjugate":
            log["trace"] = conjugate(result["learned"]["trace"], obs["lines"], stream)
            edited = transform(obs, log["trace"])
        elif method == "full" and rank < capacity:
            edited, enumerated = sparse(obs)
        else:
            edited = obs
        old = columns(obs["response"], obs["lines"])
        new = columns(edited["response"], edited["lines"])
        check(span(new) == span(old) == span(new+old), "Unfair extra information")
        if method == "algebra":
            queue = algebra(obs)[:CAP]
            combined = len(queue)
            drafts = []
            enumerated = (1 << capacity)-1
        else:
            second_rng = Random(3275000+stream)
            second = [generate(reader, edited, second_rng) for _ in range(16)]
            for w in second:
                check(bool(residual(obs["response"], w)) ==
                      bool(residual(edited["response"], w)), "Cancellation changed")
            drafts = first+second
            queue = independent(obs, drafts)
            combined = len(queue)
            for w in drafts:
                if len(queue) >= CAP:
                    break
                if w not in queue:
                    queue.append(w)
            queue = queue[:CAP]
        result[method] = dict(**log, enumerated=enumerated, initial=rank, combined=combined,
                              capacity=capacity, queue=queue, frame=ident(edited["response"]),
                              drafts=ident(drafts), generated=len(drafts))
    return result


def propose(data):
    check(set(data) == {"survey", "pin", "reader", "editor", "streams"}, "Extra worker input")
    episodes = import_memory(data["survey"].encode(), data["pin"])
    check(all(not ep["trials"] for ep in episodes), "Nonempty survey")
    reader = student(data["reader"].encode())
    model = reload(data["editor"].encode(), EDITOR)
    tables = dict(learned=scores(model), initial=scores(initial()), erased=scores(model, True),
                  local=[0, -1, 0, 1])
    plans = [plan(ep["survey"], s, reader, tables)
             for ep, s in zip(episodes, data["streams"], strict=True)]
    return dict(plans=plans, reader=reader, tables=tables)


if __name__ == "__main__":
    sys.stdout.buffer.write(pack(propose(decode(sys.stdin.buffer.read()))))
