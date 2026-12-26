"""Predict the value of the exception map before each new comparison.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B online.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choosing how much to trust the map of exceptions from past observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256

from paired_views import (ARMS, PRIMARY, IDS, HERE, WARM, buyer, coherent, digest, encode,
                          journal, load, require, schedule, seal, view)
from beliefs import BASE, translations, update, vote
from tracker import forecast, initialize, learn, reference
from shrinkage import Memory, advance, align, choose
from map_scores import delay, evaluate, finish, groups

TRACE, RESULT = HERE / "decisions.jsonl", HERE / "results.json"


def sources():
    return {f: digest(HERE / f) for f in ("tape.json", "online.py", "shrinkage.py", "map_scores.py")}


@dataclass(frozen=True)
class State:
    partial: tuple
    scalar: tuple
    memory: Memory = Memory()
    cumulative: Memory = Memory()

    def issue(self, rules, ref):
        local = forecast("partial", self.partial, rules, ref)
        rate = forecast("rate", self.scalar, rules, ref)
        p = align(local.prediction, rules[ref])
        r = align(rate.prediction, rules[ref])
        return choose(p, r, self.memory, self.cumulative), local, rate

    def observe(self, rules, ref, issued, j, label):
        choice, local, rate = issued
        hit = int((rules[ref] >> j & 1) == label)
        current, full, paid = advance(choice, self.memory, self.cumulative, j, hit)
        return State(learn("partial", local, rules, ref, j, label),
                     learn("rate", rate, rules, ref, j, label), current, full), paid


def run_stream(s, rows, aggregates, stats, output):
    spec = schedule(s)
    warm = BASE
    primary, late = Counter(), defaultdict(Counter)
    switches = defaultdict(list)
    for i in range(96):
        row = next(rows)
        require((row["s"], row["i"]) == (s, i), "Sensor order")
        rules = translations(view(row))
        if i < WARM:
            j = row["q"]
            n = buyer(row, row["truth"][0])(j)
            warm = update(warm, rules, j, vote(n))
            stats["warmup"] += 1
            if i+1 == WARM:
                ref = reference(warm)
                stats["learned_A"] += ref == spec["a"]
                states = {arm: State(initialize("partial", warm), initialize("rate", warm))
                          for arm in ARMS}
            continue

        # Freeze all outputs before any of the current buyers see a comparison.
        issued = {a: state.issue(rules, ref) for a, state in states.items()}
        stats["sensors"] += 1
        stats["different_sites"] += row["q"] != row["mapped"]
        bounds = [WARM, spec["first"], spec["second"]]
        stage = sum(i >= cut for cut in bounds[1:])
        age = i-bounds[stage]
        outcomes, evidence = {}, []
        for arm in ARMS:
            active = coherent(arm, i, spec)
            truth = row["truth"][int(not active)]
            j = row["q"] if active else row["mapped"]
            n = buyer(row, truth)(j)
            label = vote(n)
            stats["purchases"] += 1
            evidence.append((label, rules[spec["a"]] >> j & 1))
            choice = issued[arm][0]
            states[arm], paid = states[arm].observe(rules, ref, issued[arm], j, label)
            c = evaluate(choice, rules[ref], truth, paid)
            w = choice.weights
            outcomes[arm] = [j, n, w["online"], w["cumulative"], w["variance"],
                             choice.mean, choice.spread, paid, c["gain"]]
            for g in groups(arm, active, stage, age):
                aggregates[g].update(c)
                if g == "primary":
                    primary.update(c)
                if g in ("late_coherent", "late_shuffled"):
                    late[g].update(c)
            if arm in PRIMARY and stage:
                switches[arm, stage].append(w["online"])
        require(len(set(evidence)) == 1, "Different agreement bits")
        if ref == spec["a"]:
            require(len({st.scalar for st in states.values()}) == 1, "Scalar control drift")
        output.append(dict(s=s, i=i, ref=ref, outcomes=outcomes))

    times = defaultdict(list)
    for (arm, stage), weights in switches.items():
        status = coherent(arm, (spec["first"], spec["second"])[stage-1], spec)
        times["coherent" if status else "shuffled"].append(delay(weights, status))
    require(late["late_coherent"]["n"] == late["late_shuffled"]["n"], "Unequal late windows")
    gap = late["late_coherent"]["weight"]-late["late_shuffled"]["weight"]
    return dict(s=s, ref=ref, switches=[spec["first"], spec["second"]], gap=gap,
                late_n=late["late_coherent"]["n"], delays=times, **primary)


def replay(write=False):
    hashes = sources()
    rows = iter(load())
    aggregates, stats, log = defaultdict(Counter), Counter(), []
    streams = []
    for s in IDS:
        streams.append(run_stream(s, rows, aggregates, stats, log))
        if (s+1) % 8 == 0:
            print(s+1-IDS.start, "streams", flush=True)
    require(next(rows, None) is None, "Unexpected extra sensor")
    data = finish(aggregates, streams)
    raw = journal(log)
    data.update(sources=hashes, trace=sha256(raw).hexdigest(), counts=stats)
    require(hashes == sources(), "Source drift")
    seal(TRACE, raw, write)
    seal(RESULT, encode(data), write)
    print("Tracking", data["tracking_pass"], "forecast", data["forecast_pass"], stats,
          "gap", data["late_difference"], "balanced", data["summary"]["primary"]["balanced"],
          {k: v["brier"] for k, v in data["summary"]["primary"]["methods"].items()}, flush=True)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    replay(parser.parse_args().write)
