"""Disjoint training sessions, paired demonstrations and frozen predictions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 confidence geometry and observer transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed probes outside Wall 2
"""
from hashlib import sha256
from random import Random

from atlas import INPUTS, MAPS, act, inverse, require
from geometry import hull
from learner import Observer, import_lessons, infer, signature
from panels import Bench


def split():
    buttons = list(MAPS)
    Random(31600).shuffle(buttons)
    return tuple(tuple(buttons[i:i+96]) for i in range(0, len(buttons), 96))


def conjugate(a, m):
    return act(inverse(m), act(a, m))


def session(kind, seed, train, bridge, test):
    rng = Random(seed)
    public, receiver = rng.sample(MAPS, 2)
    pair = tuple(abs(v)-1 for v in public[:2])
    x = INPUTS.index(act(inverse(receiver), INPUTS[0]))
    # Local vocabulary and alignment never leave the harness.
    tokens = dict(zip(MAPS, rng.sample(range(len(MAPS)), len(MAPS)), strict=True))
    local = {a: conjugate(a, public) for a in MAPS}
    bench = Bench()
    panels = {}
    for a in sorted(MAPS, key=tokens.get):
        panels[tokens[a]] = tuple(bench.read("calibration", (local[a],), s) for s in INPUTS)
    # Encodings support equality comparisons on replies. The policy never sees
    # the permutation or coordinates used to generate a training example.
    measured = {local[a]: panels[tokens[a]] for a in MAPS}
    opaque = {r: bytes(v+1 for state in panel for v in state) for r, panel in measured.items()}
    require(len(set(opaque.values())) == len(MAPS), "Unresolved receiver responses")
    labels = {m: measured[m][x][pair[0]] == measured[m][x][pair[1]] for m in MAPS}
    trace = sha256()
    examples = {k: [] for k in (24, 96, 384)}
    for a in train:
        # h^-1 m k runs through the same 384 frames as m.
        frames = rng.sample(MAPS, len(MAPS))
        trials = [(opaque[conjugate(local[a], m)], labels[m]) for m in frames]
        for b, yes in trials:
            trace.update(b + bytes([yes]))
        for k, histograms in examples.items():
            histograms.append(infer(trials[:k]))

    observed = hull(examples[384])
    models, features = {}, {}
    for mode in ([kind, "blind"] if kind == "A" else [kind]):
        def keys(routes):
            return [signature(panels[tokens[a]], pair, mode) for a in routes]
        teacher_keys = keys(train)
        features[mode] = (keys(bridge), keys(test))
        for k, hists in examples.items():
            if mode == "blind" and k < 384:
                continue
            name = mode if k == 384 else mode + str(k)
            models[name] = Observer(zip(teacher_keys, hists, strict=True))
    stats = dict(hull=observed, feedback_sha256=trace.hexdigest(), tape=bench.receipt(),
                 train_buttons=len(train), labels=len(train)*len(MAPS),
                 feature_classes=len(models[kind].table)-1)
    return models, features, stats, examples[384]


def fit():
    a, b, bridge, test = split()
    models, keys, records, validation = {}, {}, {}, {}
    for kind, seed, train in (("A", 31601, a), ("B", 31602, b)):
        own, features, stats, hists = session(kind, seed, train, bridge, test)
        records[kind] = stats
        models.update(own)
        keys.update(features)
        validation.update(zip(train, hists, strict=True))

    predictions, unknown = {}, {}
    def freeze(name, model, mode):
        inputs = keys[mode][1]
        predictions[name] = [model.predict(x) for x in inputs]
        unknown[name] = sum(x not in model.table for x in inputs)
    for name, model in models.items():
        freeze(name, model, name if name == "blind" else name[0])

    order = list(range(len(bridge)))
    Random(31604).shuffle(order)
    extra = {}
    for giver, taker in (("A", "B"), ("B", "A")):
        lessons = [models[giver].predict(x) for x in keys[giver][0]]
        for prefix, idx in (("", range(len(bridge))), ("shuffled_", order)):
            # Recipients start from scratch without the taker's fitted model.
            recipient = import_lessons(keys[taker][0], [lessons[i] for i in idx])
            name = prefix + giver + "_to_" + taker
            freeze(name, recipient, taker)
            # Exploratory only. Fill missing keys without overwriting any
            # local observations or the student's own default.
            own = models[taker].table
            extra["fill_" + name] = [own.get(k, recipient.table.get(k, own[None]))
                                     for k in keys[taker][1]]
            unknown["fill_" + name] = sum(k not in own and k not in recipient.table
                                            for k in keys[taker][1])
    original = sha256(repr(predictions).encode()).hexdigest()
    predictions.update(extra)
    return test, predictions, validation, dict(sessions=records, unseen_on_test=unknown,
        shuffled_fixed_points=sum(i == v for i, v in enumerate(order)),
        primary_sha256=original,
        predicted_histograms_sha256=sha256(repr(predictions).encode()).hexdigest())
