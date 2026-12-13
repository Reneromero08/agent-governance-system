"""Blind worker. Each new process has only its .holo inputs and legal observations.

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

from geometry import import_memory, import_policy, inspect_episode
from ledger import LIMIT, check, decode, digest, ident, legal, pack, span

POLICY_PIN = "507bad0a2a15d4559827457b76631fc855d5a3ea8ad8d43e6826d9122cda652f"


def prioritize(words, bank, n):
    # A known linear combination can only recreate known classifications.
    # Among novel proposals prefer buttons less used by installed sensors.
    if not bank:
        return words
    vectors = [legal(w, n) for w in bank]
    rank = span(vectors)
    def key(w):
        dependent = span(vectors + [legal(w, n)]) == rank
        shared = sum(len(set(w).intersection(v)) for v in bank)
        return dependent, shared
    return sorted(words, key=key)


def request(table, index, ep):
    from pointer import generate
    state = inspect_episode(ep)
    if state["status"] != "continue":
        return dict(words=[], changed=False)
    obs = ep["survey"]
    rng = Random(700000+1000*index+len(ep["trials"]))
    words = [generate(table, obs, rng) for _ in range(LIMIT-len(ep["trials"]))]
    ordered = prioritize(words, state["instruments"], len(obs["response"]))
    return dict(words=ordered, changed=ordered[0] != words[0])


def reason(ep, unseen):
    # The only deployment inputs are observations on two fresh preparations.
    count = len(inspect_episode(ep)["instruments"])
    answers = []
    for a, b in unseen:
        check(len(a) == len(b) == count+1, "Missing instrument")
        answers.append([int(a != b), int(a[0] != b[0]),
                        int((a[0], a[-1]) != (b[0], b[-1]))])
    return answers


def work(payload):
    raw = payload["geometry"].encode()
    episodes = import_memory(raw, payload["pin"])
    if "queries" in payload:
        return [reason(e, q) for e, q in zip(episodes, payload["queries"], strict=True)]
    mode = payload["mode"]
    check(mode in ("learned", "erased"), "Unknown policy")
    from pointer import scores
    model = import_policy(payload["policy"].encode(), POLICY_PIN)
    table = scores(model, mode == "erased")
    return dict(table=table, plans=[request(table, i, ep) for i, ep in enumerate(episodes)])


if __name__ == "__main__":
    sys.stdout.buffer.write(pack(work(decode(sys.stdin.buffer.read()))))
