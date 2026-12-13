"""Retrospective control. Relearn from the pilot in isolation after each change of population.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to search for a missing joint observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite paired phase decks with constructed search priors
"""
from collections import Counter

from bridge import HOME, INITIAL, PILOT, check, decode, digest, hashes, ident, mode, preserve
from cycle import answer, basket, load, record, worker, write_to
from deck import measure

SCORES = "7c3d6956be851bedafee993ca9f6b983a68ab7cd2d9674eb1825dcd28432483e"


def reset(proc, rd):
    load(proc, (PILOT/"candidate.holo").read_bytes(), INITIAL)
    env = basket("train", rd)
    write_to(proc, {k: [w["cues"][:2] for w in v] for k, v in env.items()})
    charges = Counter()
    while True:
        msg = answer(proc)
        if "done" in msg:
            outcome = msg["done"]
            break
        label, i, slot, q = msg["buy"]
        section = "explore" if label == "acquire" else "validate"
        check(slot in (0, 1) and 0 <= i < len(env[section]), "Forbidden control input")
        total, _ = measure(env[section][i], slot, q)
        charges[label] += 1
        write_to(proc, dict(response=total))
    for label, batch in outcome["log"].items():
        check(all(len(r["path"]) <= (128 if label == "acquire" else 20) for r in batch) and
              sum(len(r["path"]) for r in batch) == charges[label], "Unmatched reset allowance")
    raw = outcome["packet"].encode()
    state = decode(raw)["geometry"]["coordinates"]
    check(state["previous"] == INITIAL and len(state["layers"]) == 1, "Reset failed")
    return state, dict(receipts=ident(outcome["log"]), packet=digest(raw), bills=dict(charges),
                       total=sum(charges.values()), output=state["layers"][-1])


def novelty(rd, prior, seen):
    known = {r["rule"] for batch in prior["work"].values() for r in batch if r["rule"] is not None}
    seen.update(known)
    raw = (HOME/f"found{rd}.holo").read_bytes()
    arms = decode(raw)["geometry"]["coordinates"]["answers"]
    data = basket("discover", rd)["fresh"]
    truth = [64*w["axis"]+w["shift"] for w in data]
    def counts(where):
        return dict(n=len(where), distinct=len({truth[i] for i in where}),
                    successes={arm: sum(row["fresh"][i]["rule"] == truth[i] for i in where)
                               for arm, row in arms.items()})
    return dict(training_rules=len(known), cumulative_rules=len(seen),
                fresh_rules=len(set(truth)),
                new_to_round=counts([i for i, t in enumerate(truth) if t not in known]),
                new_to_all=counts([i for i, t in enumerate(truth) if t not in seen]),
                previously_solved=counts([i for i, t in enumerate(truth) if t in seen]))


def run(write):
    check(hashes("scores.json")["scores.json"] == SCORES, "Only run after the locked test")
    trained, discovery = record("train"), record("discover")
    seen, cases = set(), []
    with worker("train") as proc:
        for rd in (1, 2, 3):
            original = trained[str(rd)]
            raw = (HOME/f"generation{rd}.holo").read_bytes()
            old = decode(raw)["geometry"]["coordinates"]
            fresh, info = reset(proc, rd)
            a, b = old["layers"][-1], fresh["layers"][-1]
            same = all(a.get(k) == b.get(k) for k in ("key", "output")) and a["key"] is not None
            info.update(inherited=sum(v["purchases"] for v in original["charges"].values()),
                        earlier=original["charges"]["acquire"]["purchases"],
                        same_evidence=old["evidence"][-1] == fresh["evidence"][-1],
                        same_search=same, same_weights=old["weights"] == fresh["weights"],
                        novelty=novelty(rd, original, seen))
            check(discovery[str(rd)]["parent"] == digest(raw) == original["pin"], "Record drift")
            if rd == 1:
                check(info["packet"] == original["pin"], "Positive replay failed")
            print(rd, "reuse and reset", info["inherited"], info["total"], same,
                  info["novelty"]["new_to_all"], flush=True)
            cases.append(info)
    results = dict(hashes=hashes("carryover.py", "scores.json"), rounds=cases)
    print("Retrospective", preserve("carryover.json", results, write))


if __name__ == "__main__":
    run(mode())
