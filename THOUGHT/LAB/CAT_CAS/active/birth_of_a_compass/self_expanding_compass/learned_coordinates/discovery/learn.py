"""Detect a loss of distinction, then synthesize a new rank query from public feedback.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover a missing distinction and transfer the diagnostic
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary response matrices, software only
"""
from collections import defaultdict
from functools import lru_cache
from random import Random
import sys

from common import HOME, OLD, archive, check, decode, digest, ident, keep, mode, pack, pins
from common import residual, span, worker
from diagnostic import features, policies
from geometry import import_memory
from native import Aperture, torch
from trigger import draw
from views import FULL, SLOTS, Survey, rotations

SEEDS = range(82100, 82105)
STEPS, POP, ELITE = 28, 24, 5
OLD_PINS = {
    "../diagnosis/learned.holo": "00624ce0383fc4a7e8162af0da51b64ca964c48921da4ee4bcc453049febe424",
    "../diagnosis/forecasts.json": "305627e826b5035b5e06d48e33749baa11c95724169ca865fa1f324dc3945985",
    "../diagnosis/proposals.json": "aedfbf46358e018a5d2312185e5f64081c53a303ffc2389a37c8401f33d9840d",
    "../diagnosis/diagnostic.py": "8b8af90735548bbc49f712d89aa8e6a58fb8c1efd9a81d6685a03548c9637cf2",
}
SOURCES = ("PROTOCOL.md", "common.py", "native.py", "views.py", "learn.py",
           "../SHA256SUMS", "../../SHA256SUMS", *OLD_PINS)


def public_history():
    check(pins(*OLD_PINS) == OLD_PINS, "Wrong historical observations")
    eps = import_memory((OLD/"learned.holo").read_bytes(), OLD_PINS["../diagnosis/learned.holo"])
    forecasts = decode((OLD/"forecasts.json").read_bytes())
    plans = decode((OLD/"proposals.json").read_bytes())["plans"]
    return [dict(lines=e["survey"]["lines"], response=e["survey"]["response"],
                 stream=c["stream"], queue=p["learned"]["queue"])
            for e, c, p in zip(eps, forecasts["cases"], plans, strict=True)]


def collisions(data):
    # No test scores or hidden masks. Replay the SAME previous action on both surveys.
    reader, _ = policies()
    groups = defaultdict(list)
    for i, obs in enumerate(data):
        check(set(obs) == {"lines", "response", "stream", "queue"}, "Unexpected feedback")
        view = {k: obs[k] for k in ("lines", "response")}
        first = draw(reader, view, 3175000+obs["stream"])
        x = features(view, first)
        m = Survey(view["response"])
        active, dim = m.view(m.full)
        check(x["removable"] == active.bit_count() and x["capacity"] == dim, "Old state changed")
        groups[ident(dict(features=x, support=active))].append(i)
    evidence = []
    for key, ids in groups.items():
        for i in ids:
            for j in ids:
                if i == j:
                    continue
                for word in data[i]["queue"]:
                    a, b = (residual(data[t]["response"], word) for t in (i, j))
                    if not a and b:
                        evidence.append(dict(state=key, source=i, other=j, word=word, effects=[a, b]))
                        break
    return evidence


def curriculum(data):
    # Select the lowest observed unresolved dimension. Never request a latent
    # relation, target program, width class or trial result from the apparatus.
    rng = Random(74219)
    levels = defaultdict(list)
    for obs in data:
        rows = obs["response"].copy()
        rng.shuffle(rows)
        for end in range(len(rows), 2, -1):
            s = Survey(rows[:end])
            u, d = s.view(s.full)
            if d > int(s.stable(u)):
                levels[d].append(tuple(rows[:end]))
    level = min(levels)
    pool = sorted(set(levels[level]))
    return level, rng.sample(pool, min(32, len(pool)))


class Practice:
    def __init__(self, examples):
        self.panels = []
        for rows in examples:
            # All rank probes use training views only. Memoization is across
            # masks, with equal access for every search method.
            s = Survey(rows, 1 << SLOTS)
            u, _ = s.view(s.full)
            self.panels.append((s, u, [u] if s.stable(u) else []))

    @lru_cache(maxsize=None)
    def reward(self, orbit):
        gain = hits = calls = 0
        for s, u, prior in self.panels:
            found = set()
            for m in {u & t for t in orbit} - {u}:
                calls += 1
                candidate, _ = s.view(m)
                if s.stable(candidate):
                    hits += 1
                    found.add(candidate)
            gain += span(prior+sorted(found))-len(prior)
        # Reward increasing the known stable span, breaking ties by yield.
        return gain*10001 + (10000*hits//max(1, calls))

    def score(self, pattern):
        return self.reward(tuple(rotations(pattern)))


def train(task, seed, shuffled):
    torch.manual_seed(seed)
    net = Aperture()
    generator = torch.Generator().manual_seed(seed+102030)
    rng = Random(seed+72000)
    params = list(net.parameters())
    first = [torch.zeros_like(p) for p in params]
    second = [torch.zeros_like(p) for p in params]
    trace, champion = [], None
    # Deterministic Adam updates on the elite binary samples. The neural
    # prediction is evaluated separately. A sample cannot itself be installed.
    for t in range(STEPS+1):
        logits = net()
        mask = net.emit()
        score = task.score(mask)
        trace.append(dict(epoch=t, program=mask, score=score))
        if champion is None or score > champion["score"]:
            champion = dict(epoch=t, score=score, program=mask, weights=net.export())
        if t == STEPS:
            break
        probs = torch.sigmoid(logits.detach()).clamp(.03, .97)
        batch = (torch.rand(POP, SLOTS, generator=generator, dtype=torch.double) < probs).double()
        patterns = [sum(int(v) << k for k, v in enumerate(row)) for row in batch.tolist()]
        rewards = [task.score(p) for p in patterns]
        trace[-1]["sample"] = ident([patterns, rewards])
        if shuffled:
            rng.shuffle(rewards)
        top = sorted(range(POP), key=lambda j: -rewards[j])[:ELITE]
        targets = batch[top].mean(0)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)
        net.zero_grad(set_to_none=True)
        loss.backward()
        with torch.no_grad():
            for p, a, b in zip(params, first, second, strict=True):
                g = p.grad
                if g is None:
                    continue
                a.mul_(.85).add_(g, alpha=.15)
                b.mul_(.98).addcmul_(g, g, value=.02)
                step = .025*(1-.98**(t+1))**.5/(1-.85**(t+1))
                p.addcdiv_(a, b.sqrt()+1e-8, value=-step)
    return champion, trace


def discover(data):
    evidence = collisions(data)
    if not evidence:
        return dict(triggered=False, conflicts=[], trained=0)
    level, examples = curriculum(data)
    task = Practice(examples)
    runs = []
    best = None
    for seed in SEEDS:
        a, trace = train(task, seed, False)
        b, null = train(task, seed, True)
        model = Aperture.reopen(a["weights"])
        check(model.emit() == a["program"], "Changed on reload")
        erased = model.emit(erase=True)
        rng = Random(771000+seed)
        random = [rng.randrange(FULL+1) for _ in range(POP*STEPS)]
        uniform = max(random, key=task.score)
        runs.append(dict(seed=seed, trained=trace, shuffled=null, best=a["score"],
                         shuffled_best=b["score"], erased=[erased, task.score(erased)],
                         uniform=[uniform, task.score(uniform)], core=ident(a["weights"])))
        if best is None or (a["score"], -a["epoch"]) > (best["score"], -best["epoch"]):
            best = dict(seed=seed, **a)
    return dict(triggered=True, conflicts=evidence, trained=len(runs), runs=runs, best=best,
                level=level, examples=len(examples), practice=ident(examples),
                distinct_orbits=task.reward.cache_info().currsize,
                distinct_rank_calls=sum(len(s.ranks) for s, _, _ in task.panels))


def run(write):
    archive()
    sources = pins(*SOURCES)
    data = public_history()
    result = worker("learn.py", data)
    negative = discover([data[0]]*4)
    check(result["triggered"] and not negative["triggered"] and not negative["trained"],
          "Missing or spurious conflict")
    check(pins(*SOURCES) == sources, "Inputs changed during discovery")
    record = dict(hashes=sources, inputs=ident(data), negative=negative, **result)
    print("Discovery", keep("discovery.json", record, write))
    print("Conflicts", len(result["conflicts"]), result["conflicts"][0])
    print("Practice", result["level"], result["examples"], result["distinct_orbits"])
    for r in result["runs"]:
        print(r["seed"], r["trained"][0]["score"], r["best"], r["shuffled_best"],
              r["erased"], r["uniform"])
    print("Selected", {k:v for k,v in result["best"].items() if k != "weights"})


if __name__ == "__main__":
    if sys.argv[1:] == ["worker"]:
        sys.stdout.buffer.write(pack(discover(decode(sys.stdin.buffer.read()))))
    else:
        run(mode())
