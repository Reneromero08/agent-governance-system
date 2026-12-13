"""Recount collisions, check all restored measurements and score paired discovery outcomes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to change a measurement from failed attempts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite three-variable phase decks and learned edit proposals
"""
import sys
from collections import Counter
import numpy as np

from anchor import PIN, ROOT, check, checked, decode, digest, hashes, ident, save
from compete import ARMS, direct, inputs, readers, run_trial
from enroll import FOUND, ancestor, open_record, restart
from install import stream
from measure_edit import masks
from native_updates import legacy
from wave_readout import encode


def score(values):
    packed = values[0].astype(np.int64)*5003**2+values[1].astype(np.int64)*5003+values[2]
    freq = Counter(packed.tolist())
    freq.update((-packed).tolist())
    freq[0] += 1
    return [(len(freq)-1)//2, -sum(c*(c-1)//2 for c in freq.values())]


def verify_record(case, name, item, answers, pin, margin):
    w, options = inputs(name, case, margin)
    if options is None:
        options = w.moves
    f = w.start.copy()
    # Count the signed contributions at negative table addresses. All
    # marginal sums must vanish, so no positive-address lookup is needed.
    m = w.law.reshape(-1, 16, 16)
    check(not m.sum(axis=1).any() and not m.sum(axis=2).any() and abs(m).max() <= 4, "Marginal drift")
    def responses():
        return np.stack([-2*w.law[:, row < 0].sum(axis=1) for row in f])
    value = responses()
    grade = score(value)
    check(grade == item["start"] and len(item["actions"]) <= 16 and
          item["baseline"] == (8*f.sum(axis=1)).tolist(), "Invalid start")
    previous = [0, 0]
    active = np.zeros_like(value)
    for row, quality in item["coupling"]:
        active[row] = value[row]
        check(score(active) == quality and quality >= previous, "False coupling witness")
        previous = quality
    check(sorted(u[0] for u in item["coupling"]) == [0, 1, 2], "Missing pulse")
    for i, (ix, claimed, kept, _, _) in enumerate(item["actions"]):
        check(ix in options[i], "Unauthorized candidate")
        a, b = divmod(ix, 256)
        trial = value.copy()
        trial[a] -= 2*int(f[a, b])*w.law[:, b]
        check(claimed == score(trial) and kept == (claimed > grade or
              (claimed == grade and bool(w.ties[i]))), "Edited without evidence")
        if kept:
            grade, value = claimed, trial
            f[a, b] *= -1
    check(grade == item["final"] and (responses() == value).all() and
          item["remaining"] == ident(value.tolist()), "Lost the family")
    ok = grade == [len(w.law), 0]
    length = len(item["actions"])
    check(ok == item["success"] and (ok or length == 16) and
          item["trials"] == 1+length*(16 if name == "exact" else 1), "Missing attempts")
    if not ok:
        check(item["probe"] is None and answers is None, "Unverified mechanism")
        return 17
    check(encode(f) == item["probe"] and answers is not None, "Wrong instrument")
    targets = masks(w.seed, pin, len(w.law))
    stamps = [digest(np.random.default_rng(16*w.seed+k).integers(0, 2, 2048,
                     dtype=np.uint8).tobytes()) for k in range(9)]
    check(ident(stamps) == answers["receipts"] and len(answers["replies"]) == 3, "Damaged tape")
    for target, (reply, prediction) in zip(targets, answers["replies"]):
        truth = [0, 0, 0] if target == 0 else (value[:, abs(target)-1]*2*np.sign(target)).tolist()
        check(truth == reply and target == prediction, "Wrong cold answer")
    return length


def difference(a, b, rd):
    delta = (np.array(a) <= 16).astype(int) - (np.array(b) <= 16).astype(int)
    check(len(a) == len(b) == 128, "Wrong sample")
    boot = np.random.default_rng(133700+rd).choice(delta, (10000, 128)).mean(axis=1)
    return dict(mean=float(delta.mean()), interval=np.quantile(boot, [.025, .975]).tolist(),
                wins=int(sum(delta == 1)), losses=int(sum(delta == -1)))


def costs(logs):
    completed = sum(r["success"] for r in logs)
    return dict(full_trials=sum(r["trials"] for r in logs),
                gate_candidates=sum(r["gate_candidates"] for r in logs),
                evaluated_moves=16*sum(len(r["actions"]) for r in logs),
                feature_pairs=sum(r["terms"] for r in logs), bits=768*completed,
                measurements=9*completed, rows=9*2048*completed)


def study(rd, obj, policies, template, margin, data, cold, pin):
    check(ident(obj["journal"][:rd]) == data["evidence"], "Changed inherited evidence")
    worlds = stream(rd, 20000, 128, template)
    check(data["worlds"] == [w.fingerprint() for w in worlds] and len(cold) == 128,
          "Changed installations")
    # Reconstruct every arm from the *final* core.
    votes, reset = readers(rd, template, policies)
    check(reset == data["reset"] and data["selectors"] ==
          {name: ident(v.tolist()) for name, v in votes.items()}, "Changed procedure")
    summaries, times = {}, {}
    for name in ARMS:
        logs = data["attempts"][name]
        check(len(logs) == 128, "Omitted case")
        steps = []
        for i, w in enumerate(worlds):
            check(run_trial(name, w, votes[name], margin) == logs[i], "Replay mismatch")
            steps.append(verify_record(w, name, logs[i], cold[i][name], pin, margin))
        times[name] = steps
        summaries[name] = dict(curve=[sum(t <= budget for t in steps) for budget in (4, 8, 12, 16)],
                               times=steps, costs=costs(logs))
    changes = {name: difference(times["current"], times[name], rd) for name in ARMS if name != "current"}
    main = changes["previous"]
    entry = obj["journal"][rd-1]
    info = entry["data"]
    usage = [info["exploration"]]+info["proposals"]
    training = dict(trials=sum(v["trials"] for v in usage), terms=sum(v["terms"] for v in usage),
                    samples=info["learning"]["examples"] if "learning" in info else 0,
                    active=int(np.count_nonzero(votes["current"])),
                    changed=int(np.count_nonzero(votes["current"] != votes["previous"])),
                    parameters=sum(entry.get("training", {}).get("changes", {}).values()))
    passed = (entry["retained"] and training["parameters"] > 0 and main["mean"] >= .1 and
              main["interval"][0] > 0)
    print(rd, {k: v["curve"][-1] for k, v in summaries.items()}, main, passed, flush=True)
    return dict(arms=summaries, gains=changes, training=training, passed=passed)


def retention(obj):
    import judge as old
    parent, state = ancestor(obj["source"].encode())
    weights = obj["weights"]
    history = old.regression(dict(state, weights=weights))
    policies = old.priors(weights, state["layers"], state["code"], state["pilot"])
    logs = old.checked("trials.json", old.TRIALS)
    policy = old.infer(weights, state["code"])
    trials = [old.read(device.ticket(j).open(), state["pattern"], state["code"], policy)
              for device in map(old.build, logs["cases"]) for j in range(5)]
    check(ident(trials) == logs["cold"], "Paid readout changed")
    n = 0
    for rd in (1, 2, 3):
        raw = (old.LAST/f"found{rd}.holo").read_bytes()
        from receipt import FOUND as PRIOR
        h = old.record("discover")[str(rd)]["pin"]
        rec = open_record(raw, h, PRIOR)["answers"]["edited"]
        for kind, blocks in old.basket("discover", rd).items():
            for i, world in enumerate(blocks):
                old.verify_actions(world, i, rec[kind][i], state["code"], policies[rd], False)
                n += 1
    tables, _ = legacy(weights)
    keys = encode(tables)
    check(ident(keys) == parent["summary"]["tables"], "Changed native table")
    lock = old.load("locked.json", old.BLIND)
    cold = old.load("cold.json", old.COLD)
    packet = open_record((old.HERE/"rules.holo").read_bytes(), lock["packet"], old.ANSWER)
    sessions = old.inspect_trials(old.worlds(), packet["discoveries"], cold["answers"], keys, lock, cold)
    return dict(original=history, prior_paid=len(trials), prior_paired=n,
                signed=old.census(keys)["signed"], joint=sessions)


def run(write, chain, pin, restored):
    lineage = checked("lineage.json", chain)
    proposals = checked("blind.json", pin)
    resumes = checked("restored.json", restored)
    rounds = []
    obj, policies, template, margin = restart((ROOT/"edit3.holo").read_bytes(), lineage["runs"][2]["pin"])
    previous = PIN
    for rd in range(1, 4):
        row = lineage["runs"][rd-1]
        before, rules, _, _ = restart((ROOT/f"edit{rd}.holo").read_bytes(), row["pin"])
        check(row["parent"] == previous == before["journal"][-1]["parent"] and
              before["journal"] == obj["journal"][:rd] and
              ident([v.tolist() for v in rules]) == ident([v.tolist() for v in policies[:rd+1]]),
              "Broken inheritance")
        previous = row["pin"]
        committed = proposals["runs"][rd-1]
        cold = resumes["rounds"][rd-1]
        packet = open_record((ROOT/f"probes{rd}.holo").read_bytes(), committed["pin"], FOUND)
        check(packet["parent"] == previous and cold["pin"] == committed["pin"], "Wrong predictions")
        rounds.append(study(rd, obj, policies, template, margin, packet, cold["answers"], pin))
    result = dict(hashes=hashes("lineage.json", "blind.json", "restored.json",
                               "../joint_invention/judge.py", "../joint_invention/scores.json"),
                  rounds=rounds, prior=retention(obj), verified=all(r["passed"] for r in rounds))
    print("Verified", result["verified"], save("scores.json", result, write), flush=True)


if __name__ == "__main__":
    check(len(sys.argv)==5 and sys.argv[1] in ("record", "check"), "Supply mode and commitments")
    run(sys.argv[1] == "record", *sys.argv[2:])
