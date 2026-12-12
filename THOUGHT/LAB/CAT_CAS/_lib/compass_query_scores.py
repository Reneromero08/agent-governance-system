"""FRAME: calibration. Score committed queries after opening the hidden panels."""
from collections import Counter, defaultdict
import json
from statistics import mean, median

from .compass_query_audit import DEN, SCALE, RULES, SITES, TIMING, WORLDS, check_panel, rules, schedule


def losses(choice, face, q, held, timing, age, replacement):
    error = [(p - DEN * (face >> j & 1))**2 for j, p in enumerate(choice.forecast)]
    live = sum((p - DEN * (face >> j & 1))**2 for j, p in enumerate(choice.parent))
    log = choice.log
    active = int(log[2] >= 5)
    c = dict(n=1, uses=active, loss=sum(error), changed=int(log[-1] != q),
             held=sum(error[j] for j in held), common=len(held))
    if timing:
        different = log[9] != log[10]
        c.update(live=live, early_uses=int(active and 0 <= age < 5), standby=int(log[2] >= 0),
                 tests=int(choice.testing), distinct=int(different),
                 distinct_tests=int(choice.testing and different), at80=int(log[4] == replacement))
    else:
        c.update(parent=live)
    return c


def matched_sites(counts, words, face, choice, timing):
    saved, run, test, split, site = (choice.log[k] for k in (1, 2, 9, 10, 11))
    if timing and run == 4:
        bad = words[saved] ^ face
        a, b = (bad >> k & 1 for k in (test, split))
        counts.update(n=1, challenge=a, split=b, only_challenge=int(a > b),
                      only_split=int(b > a), different=int(test != split))
    elif not timing and run >= 0:
        bad = words[saved] ^ face
        a, b = (bad >> k & 1 for k in (site, test))
        for key in (("standby", "risk") if run >= 4 else ("standby",)):
            counts[key].update(n=1, uniform=a, challenge=b, only_uniform=int(a > b),
                               only_challenge=int(b > a))


def stream(s, policies, raw, observations, batches):
    """Compare policies on the same world and exclude the union of paid sites."""
    spec = schedule(s)
    gap, fork, b = spec["gap"], spec["fork"], spec["b"]
    timing, width = policies == TIMING, len(policies)
    replacements = {"novel": b ^ 2, "third": spec["third"]}
    scores = defaultdict(lambda: {p: Counter() for p in policies})
    matched = ({w: Counter() for w in WORLDS} if timing else
               {w: dict(standby=Counter(), risk=Counter()) for w in WORLDS[1:]})
    events, seen = {}, set()
    remaining = {p: list(RULES) for p in policies}
    stored = slept = separation = None
    for i in range(96):
        public, q, *_, paid = next(observations)
        words = rules(public)
        faces = check_panel(spec, i, next(raw), public, q, words)
        if any((faces[k // width] >> site & 1) != bit for k, (site, bit) in enumerate(paid)):
            raise ValueError(f"Wrong paid answer at {(s, i)}")
        if i < 16:
            seen.add(public)
            continue
        batch = next(batches)
        if i <= fork:
            if batch[:width] * 4 != batch:
                raise ValueError("Different histories before the fork answer")
            if stored is None and batch[0].log[1] >= 0:
                stored = i - 1
            if slept is None and batch[0].log[2] >= 0:
                slept = i - 1
        if i < gap:
            seen.add(public)
            continue
        age = i - fork
        for arm in range(1 if age < 0 else 4):
            world = "gap" if age < 0 else WORLDS[arm]
            face = faces[arm]
            choices = batch[arm * width:(arm + 1) * width]
            held = set(SITES) - {c.log[-1] for c in choices}
            if age >= 0 and (timing or arm):
                baseline = choices[policies.index("split" if timing else "uniform")]
                matched_sites(matched[world], words, face, baseline, timing)
            for policy, choice in zip(policies, choices, strict=True):
                fields = losses(choice, face, q, held, timing, age, replacements.get(world))
                scores[world][policy].update(fields)
                if age < 0:
                    continue
                if not timing or (arm == 0 and age < 10):
                    scores[("early_" if age < 10 else "late_") + world][policy].update(fields)
                if arm:
                    if timing and fields["at80"] and events[policy]["first80"][world] is None:
                        events[policy]["first80"][world] = age
                    continue
                h, run, top, site = (choice.log[k] for k in (1, 2, 4, 11))
                if age == 0:
                    event = events[policy] = dict(first=None, prompt=False)
                    if timing:
                        event.update(stored=h, run=run, first80=dict.fromkeys(replacements))
                    else:
                        event.update(recorded=h, carried=run, strict=False)
                event = events[policy]
                left = remaining[policy]
                if fields["uses"] and event["first"] is None:
                    saved, carried = ((event["stored"], event["run"]) if timing else
                                      (event["recorded"], event["carried"]))
                    prompt = saved == b and carried < 5 and age in range(1, 6)
                    event.update(first=age, prompt=prompt)
                    if not timing:
                        strict = (prompt and stored in range(16, gap) and slept in range(gap, fork)
                                  and top != b and public not in seen and len(left) > 1 and fields["loss"] == 0)
                        event.update(strict=strict, candidates=len(left))
                        if strict and policy == "uniform":
                            sites = [j for j in SITES if sum((words[k] ^ face) >> j & 1 for k in left) == len(left) - 1]
                            probe = choice.log[9]
                            separation = dict(left=left, sites=sites, chosen=probe, q=q, possible=bool(sites),
                                              uniform=q in sites, challenge=probe in sites)
                if not timing:
                    remaining[policy] = [k for k in left if ((words[k] ^ face) >> site & 1) == 0]
        seen.add(public)
    record = dict(**spec, scores=scores, matched=matched)
    if timing:
        return dict(**record, events=events)
    return dict(**record, returns=events, stored=stored, slept=slept, separation=separation)


def pool(rows, timing):
    sums = pooled_counts(rows)
    n = sums["n"]
    common = sums["common"]
    stats = dict(affected=sum(row["uses"] > 0 for row in rows), fraction=sums["uses"] / n,
                 brier=sums["loss"] / (16 * n * SCALE))
    if timing:
        return dict(**stats, **sums, parent_brier=sums["live"] / (16 * n * SCALE),
                    held_brier=sums["held"] / (common * SCALE))
    return dict(**stats, n=n, uses=sums["uses"], changed=sums["changed"], common_sites=common,
                parent=sums["parent"] / (16 * n * SCALE), held=sums["held"] / (common * SCALE))


def compare(rows, first, other, timing):
    result = {}
    labels = ("wins", "ties", "losses") if timing else ("fewer", "equal", "more")
    for field in ("uses", "loss", "held"):
        d = [r[first][field] - r[other][field] for r in rows]
        result[field] = dict(zip(labels, (sum(v < 0 for v in d), d.count(0), sum(v > 0 for v in d)), strict=True))
    return result


def challenge_summary(streams, summary, policies):
    returns = {}
    for p in policies:
        rows = [s["returns"][p] for s in streams]
        delays = [r["first"] for r in rows if r["first"] is not None]
        returns[p] = dict(prompt=sum(r["prompt"] for r in rows), strict=sum(r["strict"] for r in rows),
                          ever=len(delays), mean_delay=mean(delays) if delays else None,
                          carried=Counter(str(r["carried"]) for r in rows),
                          delay=Counter(str(r["first"]) for r in rows))
    eligible = [s["separation"] for s in streams if s["separation"]]
    separation = dict(eligible=len(eligible), **{k: sum(r[k] for r in eligible)
                                               for k in ("possible", "challenge", "uniform")})
    matched = {w: {k: pooled_counts(s["matched"][w][k] for s in streams) for k in ("standby", "risk")}
               for w in WORLDS[1:]}

    def protective(g):
        u, c, comparisons = g["uniform"], g["challenge"], g["paired"]["uses"]
        return (0 < u["uses"] and 2 * c["uses"] <= u["uses"] and c["affected"] < u["affected"]
                and comparisons["fewer"] > comparisons["more"])

    def cost(w, field):
        return summary[w]["challenge"][field] - summary[w]["uniform"][field]

    criteria = dict(prevent=all(protective(summary[w]) for w in ("novel", "third")),
                    preserve=(cost("early_return", "brier") <= .02
                              and returns["challenge"]["prompt"] + 3 >= returns["uniform"]["prompt"]),
                    costs=max(cost("shuffle", "fraction"), *(cost(w, "brier") for w in WORLDS[1:])) <= .02)
    return dict(worlds=WORLDS, matched=matched, returns=returns, separation=separation,
                criteria=criteria, combined=all(criteria.values()))


def pooled_counts(rows):
    total = Counter()
    for row in rows:
        total.update(row)
    return total


def delay(times):
    valid = [v for v in times if v is not None]
    return dict(observed=len(valid), censored=len(times) - len(valid), median=median(valid) if valid else None)


def timing_summary(streams, summary, policies, paired):
    events = {}
    for p in policies:
        rows = [s["events"][p] for s in streams]
        first = [r["first"] for r in rows]
        events[p] = dict(prompt=sum(r["prompt"] for r in rows), active_at_fork=first.count(0),
                         recall=delay(first), first80={w: delay([r["first80"][w] for r in rows])
                                                      for w in ("novel", "third")})
    criteria = {}
    for p in ("switch", "fitted"):
        protect, learn = {}, {}
        for w in ("novel", "third"):
            row = summary[w]
            test, split, v = row["challenge"], row["split"], row[p]
            saves = paired[w][p]["split"]["uses"]
            wins = paired[w][p]["challenge"]["loss"]
            protect[w] = (split["uses"] > test["uses"] and 2 * v["uses"] <= split["uses"] + test["uses"]
                          and v["affected"] < split["affected"] and saves["wins"] > saves["losses"])
            learn[w] = (v["loss"] < test["loss"] and v["at80"] > test["at80"]
                        and wins["wins"] > wins["losses"]
                        and 200 * (v["loss"] - split["loss"]) <= 16 * SCALE * v["n"])
        keep = (events[p]["prompt"] + 3 >= events["uniform"]["prompt"] and
                all(50 * (summary[w][p][k] - summary[w]["uniform"][k]) <= factor * summary[w][p]["n"]
                    for w, k, factor in (("early_return", "loss", 16 * SCALE), ("shuffle", "loss", 16 * SCALE),
                                         ("shuffle", "uses", 1))))
        criteria[p] = dict(protect=protect, learn=learn, preserve=keep,
                           combined=keep and all(protect.values()) and all(learn.values()))
    matched = {w: pooled_counts(s["matched"][w] for s in streams) for w in WORLDS}
    return dict(fitted="fitted", matched=matched, events=events, paired=paired, criteria=criteria)


def report(ids, policies, records, paid, issued):
    timing = policies == TIMING
    raw = map(json.loads, records.splitlines())
    observations = map(json.loads, paid.splitlines())
    batches = iter(issued)
    streams = [stream(s, policies, raw, observations, batches) for s in ids]
    sentinel = object()
    if any(next(it, sentinel) is not sentinel for it in (raw, observations, batches)):
        raise ValueError("Trailing query data")
    summary, paired = {}, {}
    for name in streams[0]["scores"]:
        rows = [s["scores"][name] for s in streams]
        summary[name] = {p: pool([r[p] for r in rows], timing) for p in policies}
        if timing:
            paired[name] = {p: {ref: compare(rows, p, ref, True) for ref in policies}
                            for p in ("switch", "fitted")}
        else:
            summary[name]["paired"] = compare(rows, "challenge", "uniform", False)
    details = (timing_summary(streams, summary, policies, paired) if timing
               else challenge_summary(streams, summary, policies))
    return dict(policies=policies, scale=SCALE, streams=streams, summary=summary, **details)
