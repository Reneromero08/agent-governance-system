"""Reconstruct each question independently and verify discoveries after cold restart.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, separate rival explanations with one chosen instrument edit
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software decks and signed integer update rules
"""
import numpy as np

from relay_rivals import (ARMS, DECISION, INSTRUMENT, certificate, check, ident,
                          options, reopen, save, stamps)
from assessment import costs, difference, score, verify_record
from compete import direct, run_trial
from identify import derive
from install import stream
from measure_edit import deploy

NAMES = (*ARMS, "direct")


def faithful(row):
    for k, v in enumerate(row):
        gap = k//16
        shift = (1+k//2%8)*(-1 if k%2 else 1)
        if gap == 0 and shift < 0:
            continue
        if v != int(gap == 0)-int(gap+shift == 0):
            return False
    return True


def alternatives(world):
    # Construct pairs by explicit equality of the two unchanged readings.
    f = world.start
    laws = np.vstack((world.law, -world.law, np.zeros(256, np.int32)))
    readings = (laws @ f.T).tolist()
    pairs = []
    for axis in range(3):
        seen = {}
        for i, x in enumerate(readings):
            key = tuple(x[:axis]+x[axis+1:])
            for j in seen.setdefault(key, []):
                gap = x[axis]-readings[j][axis]
                if abs(gap) <= 16:
                    pairs.append((axis, i, j, gap))
            seen[key].append(i)
    output = []
    for row in world.moves[:4]:
        table = np.zeros((16, 144), np.int32)
        work = 0
        for a, i, j, gap in pairs:
            for k, ix in enumerate(row.tolist()):
                if ix//256 != a:
                    continue
                work += 1
                loc = ix%256
                dx = int(f[a, loc])*(int(laws[j, loc])-int(laws[i, loc]))
                if dx:
                    index = 16*(abs(gap)//2)+2*(abs(dx)-1)+int(gap*dx < 0)
                    table[k, index] += 1
        output.append((table, work))
    return output


def examine(world, record, rules, old):
    check(world.fingerprint() == record["installation"], "Wrong calibration case")
    rows = alternatives(world)
    base = score(world.start @ world.law.T)[1]
    result = {}
    for arm in ARMS:
        data = record["arms"][arm]
        live = list(range(len(rules)))
        steps = data["steps"]
        check(1 <= len(steps) <= 4, "Trial limit")
        sizes = []
        for k, event in enumerate(steps):
            check(len(live)>1, "Extra trial")
            counts, work = rows[k]
            pred = (counts @ rules.T).tolist()
            # Count agreeing ordered pairs directly, including diagonal terms.
            def match(r):
                return sum(r[i] == r[j] for i in live for j in live)
            choice = min(range(16), key=lambda index: match(pred[index]))
            if arm == "passive":
                choice = 0
            if arm == "inherited":
                rank = (counts @ old).tolist()
                choice = rank.index(max(rank))
            flip = int(world.moves[k, choice])
            new = world.start.copy()
            new[flip//256, flip%256] *= -1
            effect = score(new @ world.law.T)[1]-base
            live = [i for i in live if pred[choice][i] == effect]
            check(event == dict(choice=choice, edit=flip, predicted=pred[choice], effect=effect,
                                live=live, pairs=work), "Incorrect diagnostic receipt")
            check(live, "Truth lost")
            sizes.append(len(live))
        check(len(live)==1 or len(steps)==4, "Premature stop")
        sizes.extend([sizes[-1]]*(4-len(sizes)))
        released = live[0] if sizes[1] == 1 else None
        check(released == data["released"] and (released is None or faithful(rules[released])),
              "Bad release at second trial")
        result[arm] = sizes
    return result


def run(write, choice_pin, probe_pin):
    prior = reopen("choices.holo", choice_pin, DECISION)
    probes = reopen("instruments.holo", probe_pin, INSTRUMENT)
    check(probes["decisions"] == choice_pin, "Broken handoff")
    fitting, rules, old, template, margin = derive(prior["source"].encode())
    check(prior["procedure"] == fitting, "Changed hypothesis space")
    exact = [i for i, row in enumerate(rules) if faithful(row)]
    check(len(exact)==1, "Wrong number of universally correct programs")
    calibration = stream(3, 200000, 128, template)
    deployment = stream(3, 210000, 128, template)
    check(len({w.fingerprint() for w in calibration+deployment}) == 256, "Repeated task")
    sizes, restored = [], []
    times = {key: [] for key in NAMES}
    logs = {key: [] for key in NAMES}
    for task, log, test, sealed in zip(calibration, prior["trials"], deployment,
                                       probes["discoveries"], strict=True):
        sizes.append(examine(task, log, rules, old))
        check(test.fingerprint() == sealed["world"], "Wrong deployment")
        records = sealed["runs"]
        saved = {k: v for k, v in records.items() if v is not None}
        answers = deploy(test, saved, probe_pin)
        restored.append(answers)
        for arm in NAMES:
            key = log["arms"][arm]["released"] if arm in ARMS else exact[0]
            attempt = records[arm]
            if key is None:
                check(attempt is None, "Unresolved release")
                times[arm].append(17)
                continue
            program = direct() if arm == "direct" else rules[key]
            check(run_trial(arm, test, program, margin) == attempt, "Discovery drift")
            logs[arm].append(attempt)
            length = verify_record(test, arm, attempt, answers[arm], probe_pin, margin)
            times[arm].append(length)
    summary = {}
    for arm in NAMES:
        record = dict(discoveries=sum(t<=16 for t in times[arm]), costs=costs(logs[arm]),
                      attempts=times[arm])
        if arm in ARMS:
            steps = [q["arms"][arm]["steps"] for q in prior["trials"]]
            record.update(singleton=[sum(z[arm][i]==1 for z in sizes) for i in range(4)],
                          primary_queries=sum(min(len(s),2) for s in steps),
                          total_queries=sum(map(len, steps)),
                          primary_pairs=sum(e["pairs"] for s in steps for e in s[:2]),
                          total_pairs=sum(e["pairs"] for s in steps for e in s))
        summary[arm] = record
        print(arm, record.get("singleton"), record["discoveries"], flush=True)
    gains = {name: difference(times["active"], times[name], 9) for name in NAMES[1:]}
    passed = gains["passive"]["mean"] >= .1 and gains["passive"]["interval"][0] > 0
    print("Primary", passed, gains, flush=True)
    hashes = dict(stamps(), **{"choices.holo": choice_pin, "instruments.holo": probe_pin})
    result = dict(hashes=hashes, proof=certificate(), arms=summary, gains=gains, passed=passed,
                  sizes=sizes, answers=restored, survivor=exact[0], vote=ident(rules[exact[0]].tolist()))
    save("results.json", result, write)


if __name__ == "__main__":
    run(*options(2))
