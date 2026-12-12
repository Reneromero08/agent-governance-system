"""Evaluate frozen Compass questions on paired histories and matched counterfactuals.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B challenge.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choosing a paid comparison to challenge a remembered translation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import argparse
from collections import Counter, defaultdict

from acquire import HERE, IDS, encode, records, require, schedule, seal, worlds
from questions import DEN, POLICIES, blind, library, source_hashes
from tabulate import NEGATIVE, SCALE, WORLDS, finish, score

RESULT = HERE / "results.json"


def contradiction(c, word, rules):
    h, q, j = c.state[1], c.site, c.state[9]
    mask = word ^ rules[h]
    u, a = mask >> q & 1, mask >> j & 1
    return dict(n=1, uniform=u, challenge=a, only_uniform=u*(1-a), only_challenge=a*(1-u))


def separate(c, rules, left):
    b = c.state[1]
    require(b in left and len(left) >= 2, "No strict recall here")
    rivals = [rules[b] ^ rules[k] for k in left if k != b]
    sites = [j for j in range(16) if all(mask >> j & 1 for mask in rivals)]
    return dict(left=left, sites=sites, q=c.site, chosen=c.state[9], possible=bool(sites),
                uniform=c.site in sites, challenge=c.state[9] in sites)


def stream(s, rows, batches):
    spec = schedule(s)
    b, gap, fork = (spec[k] for k in ("b", "gap", "fork"))
    scores = defaultdict(lambda: {p: Counter() for p in POLICIES})
    matched = {name: dict(standby=Counter(), risk=Counter()) for name in NEGATIVE}
    left = {p: list(range(96)) for p in POLICIES}
    events, seen = {}, set()
    separation = stored = slept = None
    for i in range(96):
        row = next(rows)
        x, q = row["public"], row["q"]
        if i < 16:
            seen.add(x)
            continue
        batch = next(batches)
        original = batch[0]
        if i <= fork:
            require(batch[:4]*4 == batch, "Premature world divergence")
            if stored is None and original.state[1] >= 0:
                stored = i-1
            if slept is None and original.state[2] >= 0:
                slept = i-1
            if slept is None:
                require(batch == [original]*16, "Choice before standby")
        if i < gap:
            seen.add(x)
            continue
        targets = worlds(row, spec)
        rules = library.translations(x)
        for idx, (name, target) in enumerate(zip(WORLDS, targets, strict=True)):
            choices = batch[4*idx:4*idx+4]
            groups = ["gap"] if i < fork else [name, ("early_" if i < fork+10 else "late_")+name]
            for p, counts in zip(POLICIES, score(choices, target, q), strict=True):
                for group in groups:
                    scores[group][p].update(counts)
            if i < fork:
                break
            if idx:
                uniform = choices[0]
                run = uniform.state[2]
                if run >= 0:
                    counts = contradiction(uniform, target, rules)
                    matched[name]["standby"].update(counts)
                    if run >= 4:
                        matched[name]["risk"].update(counts)
                continue
            for p, c in zip(POLICIES, choices, strict=True):
                _, h, run, _, top = c.state[:5]
                if i == fork:
                    events[p] = dict(carried=run, recorded=h, first=None, prompt=False, strict=False)
                event = events[p]
                possible = left[p]
                require(b in possible, "True rule lost from fresh set")
                if run >= 5 and event["first"] is None:
                    t = i-fork
                    prompt = event["recorded"] == b and event["carried"] < 5 and 1 <= t <= 5
                    exact = all(z == DEN*(target >> j & 1) for j, z in enumerate(c.forecast))
                    strict = (prompt and stored is not None and 16 <= stored < gap
                              and slept is not None and gap <= slept < fork
                              and top != b and len(possible) >= 2 and exact and x not in seen)
                    event.update(first=t, prompt=prompt, strict=strict, candidates=len(possible))
                    if p == "uniform" and strict:
                        separation = separate(c, rules, possible)
                left[p] = [k for k in possible if not ((rules[k] ^ target) >> c.site & 1)]
        seen.add(x)
    return dict(s=s, **spec, stored=stored, slept=slept, returns=events, separation=separation,
                scores=scores, matched=matched)


def evaluate(issued, write=False):
    rows, batches = records(), iter(issued)
    streams = [stream(s, rows, batches) for s in IDS]
    require(next(rows, None) is None and next(batches, None) is None, "Trailing data")
    result = finish(streams)
    sources = source_hashes(HERE, ("challenge.py", "tabulate.py", "purchase.py", "blind.json", "tape.json"))
    result.update(hashes=sources, scale=SCALE, worlds=WORLDS, policies=POLICIES)
    seal(RESULT, encode(result), write)
    for name in ("gap", "early_return", "return", *NEGATIVE):
        table = result["summary"][name]
        print(name, table["uniform"]["n"], [(p, table[p]["uses"], table[p]["affected"],
              round(table[p]["brier"], 5)) for p in POLICIES])
    print("Prompt", [result["returns"][p]["prompt"] for p in POLICIES])
    print("Uniform histories", result["separation"], result["matched"])
    print("Registered decisions", result["criteria"])
    return result


def replay(write=False):
    return evaluate(blind(), write)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--write", action="store_true")
    flags.add_argument("--check", action="store_true")
    replay(parser.parse_args().write)
