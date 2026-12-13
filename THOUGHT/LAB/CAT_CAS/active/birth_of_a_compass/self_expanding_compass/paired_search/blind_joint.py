"""Controller with no access to wiring, verifier outcomes, hidden seeds or the deck code.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to search for a missing joint observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite paired phase decks with constructed search priors
"""
import sys

from bridge import check, decode, digest, ident, pack
from origin import restrict_reads
if __name__ == "__main__":
    restrict_reads({"deck.py", "cycle.py", "judge_joint.py", "test_pair.py"})
from hunter import FEATURES, ask, controls, encode_mass, estimate, factor, grade, recover
from plastic import fit
from receipt import FOUND, KIND, open_record, restore, wrap


def send(obj):
    sys.stdout.buffer.write(pack(obj)+b"\n")
    sys.stdout.buffer.flush()


def receive(fields):
    obj = decode(sys.stdin.buffer.readline())
    check(type(obj) is dict and set(obj) == set(fields.split()), "Unexpected channels")
    return obj


def buy(section, idx, slot, word):
    send(dict(buy=[section, idx, slot, word]))
    return receive("response")["response"]


def search(cues, code, mass, section, limit=20, random=False):
    records = []
    for i, v in enumerate(cues):
        def meter(slot, word):
            return buy(section, i, slot, word)
        r = ask(v, code, mass, meter, limit, 9100+i if random else None)
        records.append(r)
    return records


def brief(r):
    return dict(rule=r["rule"], work=r["work"], path=[64*a+b for a, b, *_ in r["trace"]],
                history=ident(r["trace"]), remaining=ident(r["unresolved"]))


def diagnose(records):
    return next((dict(index=i, **r) for i, r in enumerate(records) if r["rule"] is None), None)


def train(state, ranks, pin):
    msg = receive("explore validate")
    exp, val = msg["explore"], msg["validate"]
    check(len(exp) == 48 and len(val) == 32, "Missing training cases")
    code, old = state["code"], state["weights"]
    prior = search(val, code, ranks[-1], "prior")
    witness = diagnose(prior)
    observations = {"prior": prior}
    evidence = []
    decision = dict(parent=pin, cause=witness, start=ident(old), before=grade(prior),
                    validation={}, fit=None, prediction=None)
    winner = grade(prior)
    chosen, target = None, None
    if witness is not None:
        data = search(exp, code, ranks[-1], "acquire", limit=128)
        observations["acquire"] = data
        evidence = [r["rule"] for r in data]
        check(None not in evidence, "Incomplete exploration")
        for key in FEATURES:
            logits = estimate(key, evidence)
            weights = factor(key, encode_mass(logits))
            attempts = search(val, code, weights, key)
            observations[key] = attempts
            value = grade(attempts)
            decision["validation"][key] = value
            if value > winner:
                chosen, target, winner = key, logits, value
    weights, skill = old, dict(key=None)
    if chosen is not None:
        candidate, output, history = fit(old, state["layers"], target, chosen, code, state["pilot"])
        decision["fit"] = history
        if candidate is not None:
            weights, skill = candidate, output
            decision["prediction"] = "More two-cue discoveries by purchase 20 on fresh installations"
    decision.update(chosen=skill["key"], next_weights=ident(weights), receipts=ident(observations))
    new = dict(state, weights=weights, previous=pin, layers=state["layers"]+[skill],
               updates=state["updates"]+[decision], evidence=state["evidence"]+[evidence])
    raw = wrap(KIND, new)
    _, checked = restore(raw, digest(raw))
    if skill["key"] is not None:
        check(checked[-1] == factor(chosen, encode_mass(target)), "Skill changed in storage")
    return dict(packet=raw.decode(), log={k: [brief(r) for r in v] for k, v in observations.items()})


def competition(state, ranks):
    obs = state["evidence"][-1]
    arms = controls(obs)
    key = state["layers"][-1]["key"]
    direct = factor(key, encode_mass(estimate(key, obs))) if key is not None else ranks[-2]
    return dict(arms, random=arms["original"], direct=direct, prior=ranks[-2], edited=ranks[-1])


def discover(state, ranks, pin):
    groups = receive("fresh null")
    check(len(groups["fresh"]) == 128 and len(groups["null"]) == 16, "Wrong test shape")
    answers = {}
    for label, weights in competition(state, ranks).items():
        cases = {}
        for group, cues in groups.items():
            reads = search(cues, state["code"], weights, label+"."+group, random=label == "random")
            cases[group] = [brief(r) for r in reads]
        answers[label] = cases
    raw = wrap(FOUND, dict(parent=pin, answers=answers))
    return dict(packet=raw.decode())


def follow(state, pin):
    task = receive("file sha cues")
    raw = task["file"].encode()
    found = open_record(raw, task["sha"], FOUND)
    check(wrap(FOUND, found) == raw and found["parent"] == pin, "Broken recovery")
    results = {}
    for label, groups in found["answers"].items():
        cases = []
        for i, entry in enumerate(groups["fresh"]):
            rule = entry["rule"]
            if rule is None:
                cases.append(None)
                continue
            check(ident([rule]) == entry["remaining"] and 0 <= rule < 384, "Uncertified release")
            sample = dict(rule=rule, unresolved=[rule])
            answers = []
            for j, cue in enumerate(task["cues"][i]):
                probe = recover(state["code"], sample, cue)
                reading = buy(label+".follow", i, 2+j, probe)
                answers.append([probe, int(reading < 0) if reading else None])
            cases.append(answers)
        results[label] = cases
    return dict(results=results)


def main():
    task = sys.argv[1]
    while True:
        record = receive("pin packet")
        if not record["pin"]:
            return
        pin = record["pin"]
        state, ranks = restore(record["packet"].encode(), pin)
        send(dict(loaded=ident([state["code"], ranks])))
        if task == "train":
            outcome = train(state, ranks, pin)
        elif task == "discover":
            outcome = discover(state, ranks, pin)
        else:
            check(task == "follow", "Bad stage")
            outcome = follow(state, pin)
        send(dict(done=outcome))


if __name__ == "__main__":
    main()
