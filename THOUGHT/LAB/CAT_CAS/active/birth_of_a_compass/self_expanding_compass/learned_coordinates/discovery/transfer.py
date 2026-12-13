"""Freeze all cold-start answers and sensor queues before checking test outcomes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover a missing distinction and transfer the diagnostic
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary response matrices, software only
"""
from random import Random

from common import HOME, OLD, archive, check, ident, keep, mode, pins, read, span, worker
from admit import TRAINED
from cohorts import prepare, public
from cold import PIN, publish
from deploy import continuation
from diagnostic import features, load, policies, predict
from ledger import legal
from native import Aperture
from pointer import algebra
from relearn import basis, rotate
from search import explore, random_views
from trial import certificate
from trigger import draw
from views import bits

ADMITTED = "7f77637dd2f553b36a5785299740d3d75b9d181c60adcf30c6caa996c6855747"
PREVIOUS = "ce3c2e487c2cb82a173ef06bed9537aff9cd3463b8a4b82add0f58cf6b4bdd70"
ARMS = ("learned", "old", "once", "random", "algebra")
FILES = ("admission.json", "aperture.holo", "transfer.py", "cold.py", "cohorts.py",
         "../diagnosis/diagnosis.holo", "../diagnosis/diagnostic.py", "../deploy.py",
         "../../student.holo", "../decorrelated.holo", "../../pointer.py")


def relabel(surveys):
    rng = Random(82117)
    transformed, permutations = [], []
    for s in surveys:
        mix = basis(s["lines"], rng)
        order = list(range(len(s["response"])))
        rng.shuffle(order)
        data = [rotate(s["response"][j], mix) for j in order]
        transformed.append(dict(lines=s["lines"], response=data))
        permutations.append(order)
    return transformed, permutations


def blind(surveys):
    log = read("discovery.json", TRAINED)
    pattern = Aperture.reopen(log["best"]["weights"]).emit()
    warm_raw = [explore(s["response"], pattern) for s in surveys]
    warm = [publish(r) for r in warm_raw]
    transformed, orders = relabel(surveys)
    joint = surveys+transformed
    result = worker("cold.py", dict(packet=(HOME/"aperture.holo").read_text(), surveys=joint))
    check(result["pattern"] == pattern and result["view"] == ident(joint), "Wrong worker")
    cold, alternate = result["answers"][:len(surveys)], result["answers"][len(surveys):]
    check(ident(warm) == ident(cold), "Warm and cold bytes disagree")
    truncations = []
    for i, (original, changed, order) in enumerate(zip(cold, alternate, orders, strict=True)):
        if not original["complete"]:
            raw = explore(transformed[i]["response"], pattern)
            check(publish(raw) == changed, "Changed withheld result")
            partial = {sum(1 << order[k] for k in bits(m)) for m in raw["family"]}
            truncations.append(dict(index=i, original=original["withheld"],
                                    relabel=changed["withheld"], ranks=original["ranks"],
                                    raw_disagreement=(set(warm_raw[i]["family"]) != partial)))
        mapped = {sum(1 << order[k] for k in bits(m)) for m in changed["family"]}
        check(set(original["family"]) == mapped and
              original["status"] == changed["status"] and original["complete"] == changed["complete"],
              "Diagnostic changed under a fresh basis and permutation")
    return cold, dict(warm=ident(warm), cold=ident(cold), transformed=ident(alternate),
                      truncations=truncations,
                      transformed_input=ident(transformed), compared=len(cold))


def extend(r, old, taps):
    # Independence here is purely in button space. The sensor must still
    # pass actual measurement, proof and novelty checks later.
    vectors, queue = [], []
    for w in r["words"]:
        v = legal(w, taps)
        if span(vectors+[v]) > len(vectors):
            vectors.append(v)
            queue.append(w)
    if not r["complete"]:
        for w in old["queue"]:
            if w not in queue:
                queue.append(w)
    return dict(queue=queue[:8], ranks=r["ranks"], status=r["status"])


def propose(cases, surveys, answers, pattern):
    reader, editor = policies()
    tree = load((OLD/"diagnosis.holo").read_bytes(), PREVIOUS)["probe"]
    plans, records = [], []
    for case, obs, learned in zip(cases, surveys, answers, strict=True):
        # No family or private state is used here. Paired presentations share
        # the same sampling stream, including the matched random control.
        s = case["stream"]
        rows = obs["response"]
        first = draw(reader, obs, 3175000+s)
        x = features(obs, first)
        decision = predict(tree, x)
        old = continuation(obs, first, reader, editor, s, decision["call"])
        partial = explore(rows, pattern, limit=1)
        random = random_views(rows, learned["ranks"], s)
        check(random["ranks"] <= learned["ranks"], "Unmatched cost")
        new = dict(learned=learned, once=partial, random=random)
        plan = {k: extend(r, old, len(rows)) for k, r in new.items()}
        # Separate exact reference. It does not supply the learned queue.
        plan["algebra"] = dict(queue=algebra(obs)[:8])
        plan["old"] = old
        for v in plan.values():
            check(len(v["queue"]) <= 8, "Trial budget")
            for w in v["queue"]:
                legal(w, len(rows))
        records.append(dict(x=x, old=decision, first=ident(first), **new))
        plans.append(plan)
    return plans, records


def run(write):
    archive()
    inputs = pins(*FILES)
    admission = read("admission.json", ADMITTED)
    check(admission["hashes"]["aperture.holo"] == PIN, "Different memory")
    cases, _, initial = prepare()
    surveys = public(initial)
    answers, restart = blind(surveys)
    print("Restart and relabeling", restart, flush=True)
    plans, records = propose(cases, surveys, answers, admission["program"])
    twins = {}
    for i, c in enumerate(cases):
        if c["kind"] in ("legal", "twin"):
            twins.setdefault(c["seed"], []).append(i)
    pairs = [ids for ids in twins.values() if len(ids) == 2]
    check(len(pairs) == 12 and all(plans[i] == plans[j] and records[i] == records[j]
                                 for i, j in pairs), "Distinguishable twin before measurement")
    check(inputs == pins(*FILES), "Changed actors")
    result = dict(hashes=inputs, restart=restart, proof=certificate(), cases=cases, view=ident(surveys),
                  plans=plans, records=records)
    print("Sealed programs", keep("proposals.json", result, write), flush=True)


if __name__ == "__main__":
    run(mode())
