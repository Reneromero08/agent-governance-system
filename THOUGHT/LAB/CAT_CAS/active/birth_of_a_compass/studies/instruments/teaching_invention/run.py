"""Open the larger devices only after verifying the frozen teaching artifact.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 experiment selection and Q34 teaching instrument discovery
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
from random import Random

from exhaustive import census
from learner import expand, independent, policies
from ring import Ring, rank, sample, require
from train import HERE, LESSON, Session, cost, digest, encode, sources as training_files, train

RESULT = HERE / "results.json"
FROZEN = "9e9377cf6a378a8f73950a558707fc9b885aa0984c9a9dc6e6ded3b6ea8b672d"


def sources():
    return {**training_files(), **{n: digest(HERE/n) for n in
                                   ("lesson.json", "run.py", "exhaustive.py")}}


def run_case(p, i, height, code, sealed=False):
    seed = 70000 + 1000*p + i
    f = sample(p, height, Random(seed+1000000))
    dev = Ring(p, f, seed, sealed)
    view = Session(dev)
    budget = p.bit_length()-1
    trials = []
    for name, policy in policies(p, code):
        history = []

        def ask(mask):
            require(len(history) < budget, "Exceeded query budget")
            result = view.query(mask)
            history.append((mask, result))
            return result

        selected = policy(ask)
        first = next((m for m, result in history if result == "split"), None)
        require(selected == first, "Did not freeze first split")
        used = len(history)
        while len(history) < budget:
            ask((1 << p)-1)
        trials.append(dict(name=name, selected=selected, used=used, log=history))
    # No feedback from any held-out state before every policy has frozen.
    dev.check_buttons(sealed)
    h = rank(f, p)-1
    require(height is None or h == height, "Incorrect stratum")
    checked = {}
    scores = defaultdict(list)
    errors = 0
    for t in trials:
        mask = t["selected"]
        if mask is not None and mask not in checked:
            checked[mask] = view.check(mask)
        hit = checked.get(mask, False)
        errors += mask is not None and not hit
        scores[t["name"]].append(int(hit))
    return dict(seed=seed, table=f, height=h, ports=dev.ports, bank=dev.bank, roles=view.roles,
                trials=trials, verified=checked, errors=errors, scores=dict(scores),
                partial=sum(o == "partial" for o in view.replies.values()),
                audit=dev.audit())


def study(p, group, code):
    if group == "balanced":
        cases = [(i, 1+i//8) for i in range(8*(p-1))]
    elif group == "uniform":
        cases = [(i, None) for i in range(8*(p-1), 8*(p-1)+64)]
    elif group == "sealed":
        cases = [(i, 1+i//8) for i in range(0, 8*(p-1), 8)]
    else:
        raise ValueError(group)
    rows = [run_case(p, i, h, code, group == "sealed") for i, h in cases]
    rates, successes = {}, {}
    for name in rows[0]["scores"]:
        # Average over all tied instructions for each device first.
        wins = sum(Fraction(sum(r["scores"][name]), len(r["scores"][name])) for r in rows)
        rates[name] = str(wins/len(rows))
        successes[name] = str(wins)
    counts = Counter()
    for r in rows:
        counts.update(r["audit"]["trials"])
    learned = [next(t for t in r["trials"] if t["name"] == "taught") for r in rows]
    result = dict(p=p, group=group, n=len(rows), credit=successes, rates=rates,
                  possible_codes=independent(p), per_policy=cost(p, p.bit_length()-1),
                  calls=dict(counts), phases=sum(r["audit"]["tape"]["phase_trials"] for r in rows),
                  partial=sum(r["partial"] for r in rows), errors=sum(r["errors"] for r in rows),
                  used=dict(Counter(t["used"] for t in learned)),
                  distinct=len({t["selected"] for t in learned} - {None}),
                  selection_by_height={h: sorted({t["selected"] for r,t in zip(rows, learned, strict=True)
                                                 if r["height"] == h and t["selected"] is not None})
                                       for h in range(1,p)},
                  sample=rows[0], rows_sha256=sha256(encode(rows)).hexdigest())
    print(p, group, len(rows), rates, "errors", result["errors"], flush=True)
    return result


def replay(write=False):
    initial = sources()
    require(digest(LESSON) == FROZEN, "Lesson changed after training")
    teacher = train()
    code = teacher["message"]
    arms = {str(p)+"_"+g: study(p, g, code) for p, g in
            ((16, "balanced"), (32, "balanced"), (16, "uniform"), (32, "uniform"), (32, "sealed"))}
    audit = {str(p): census(p, code) for p in (8, 16)}
    print("Exhaustive", {p: (a["hits"], a["comparisons"]) for p,a in audit.items()}, flush=True)
    teacher_trials = sum(sum(r["audit"]["trials"].values()) for r in teacher["records"])
    data = dict(sha256=initial, message=code, arms=arms, census=audit,
                restored=teacher_trials+sum(sum(a["calls"].values()) for a in arms.values()),
                phases=sum(r["audit"]["tape"]["phase_trials"] for r in teacher["records"]) +
                       sum(a["phases"] for a in arms.values()),
                sizes={str(p): len(set(expand(p, code))) for p in (8, 16, 32)})
    require(initial == sources(), "Inputs changed during evaluation")
    raw = encode(data)
    if write:
        RESULT.write_bytes(raw)
    require(RESULT.read_bytes() == raw, "Report differs from replay")
    print("Exact replay", digest(RESULT), flush=True)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--write", action="store_true", help="Replace the evaluation report")
    flags.add_argument("--check", action="store_true", help="Verify exact replay (default)")
    replay(parser.parse_args().write)
