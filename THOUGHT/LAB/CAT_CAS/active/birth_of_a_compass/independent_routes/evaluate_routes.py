"""Assess paid policies on the same blind layouts, with explicit failure controls.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B routes.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 discovering shared controls and independent routes to the task
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import product
import json

from routing import (ALL_FACES, LAYOUTS, LOCAL, TASK, attachments, cost, family, first,
                     forecast, incident, live, permitting_redirect, plurality, route_decision)
from apparatus_routes import require, wires


def evaluate(trial, a, b, picked, fee, status):
    if picked is None:
        return None, fee, status, None
    _, audit = trial.check(a, b, picked)
    return forecast(audit, fee, trial.votes)


class Scores:
    def __init__(self):
        self.data = defaultdict(Counter)

    def add(self, name, trial, outcome):
        c = self.data[name]
        answer, paid, reason, pair = outcome
        require(0 <= paid <= 128, "Over budget")
        c["n"] += 1
        c["units"] += paid
        c[reason] += 1
        c["false_refusals"] += int(reason == "no_link" and trial.mixed)
        if pair is not None:
            i, j = pair
            groups = trial.row["groups"]
            c["bad_link"] += int(groups[i] != groups[j])
        if answer is None:
            c["loss"] += 1
            c["withheld"] += 1
        else:
            hit, transferred, loss = trial.scores[answer]
            c["loss"] += loss
            c["right"] += hit
            c["wrong"] += 1-hit
            c["transfer"] += transferred

    def summary(self):
        result = {}
        for name, c in self.data.items():
            n = c["n"]
            result[name] = dict(n=n, mean_cost=round(c["units"]/n, 6), loss=round(c["loss"]/n, 10),
                                right=c["right"], wrong=c["wrong"], withheld=c["withheld"],
                                transfer=c["transfer"], false_refusals=c["false_refusals"],
                                bad_link=c["bad_link"], reasons={k: c[k] for k in
                                ("no_link", "no_access", "cap", "weak", "unresolved", "invalid",
                                 "setup", "answer") if c[k]})
        return result


def table_hash(table):
    return sha256(json.dumps(table, separators=(",", ":")).encode("ascii")).hexdigest()


def stress(counts, commands, p, raw):
    complete = family(commands, dict(enumerate(raw)))
    task = family(commands, {3: raw[3]})
    for key, options, good in (("all", complete, complete == (p,)),
                               ("task", task, live(task) == incident(p, 3))):
        status = "invalid" if not options else "correct" if good else "wrong"
        counts[f"stress_{key}_{status}"] += 1


def stable(t, counts, scores):
    cmd = t.commands
    log = []
    for p in LAYOUTS:
        counts["trials"] += 1
        path = wires(p)
        truth = incident(p, 3)
        if not t.valid:
            for key in ("largest", "all", "task"):
                scores.add(key, t, (None, 0, "setup", None))
            continue
        obs, noisy = t.probe(path, 0)
        local = family(cmd, {i: obs[i] for i in LOCAL})
        complete = family(cmd, dict(enumerate(obs)))
        single = family(cmd, {3: obs[3]})
        options = attachments(local)
        counts["local_exact"] += int({q[:3] for q in local} == {p[:3]})
        counts["task_exact"] += int(live(single) == truth)
        counts["layout_exact"] += int(complete == (p,))
        counts["local_certified"] += int(bool(live(local)))
        counts["local_has_none"] += int(0 in options)
        counts["promised_unique"] += int(bool(truth) and len(options - {0}) == 1)
        counts[f"local_options_{len(options)}"] += 1
        counts[f"task_layouts_{len(single)}"] += 1
        counts["reachable"] += int(bool(truth))
        counts["reachable_mixed"] += int(bool(truth) and t.mixed)
        stress(counts, cmd, p, noisy)
        choice = plurality(local)
        counts["largest_connected"] += int(choice is not None and path[choice] == 0)
        decisions = []
        for name, receivers, candidates in (("largest", LOCAL, local), ("all", ALL_FACES, complete),
                                             ("task", TASK, single)):
            if name == "largest":
                picked = None if choice is None else (choice, choice)
                reason = "invalid" if not candidates else "unresolved"
            else:
                picked, reason = route_decision(candidates, candidates)
            outcome = evaluate(t, path, path, picked, cost(cmd, receivers), reason)
            scores.add(name, t, outcome)
            if truth and t.mixed:
                scores.add(name+"_reachable_mixed", t, outcome)
            if not truth:
                scores.add(name+"_no_access", t, outcome)
            if p == (0, 0, 1, 1):
                scores.add(name+"_two_decoys_one_bank", t, outcome)
            if p == (0, 1, 2, 2):
                scores.add(name+"_two_decoys_separate", t, outcome)
            decisions.append((picked, outcome))
        log.append([obs, noisy, decisions])
    if not t.valid:
        return
    # A coherent shared fault and the split-task twin give the observer
    # the same three displays, the same alleged task display and the same votes.
    redirected, check = t.twin()
    trusting = family(cmd, dict(enumerate(redirected)))
    honest = permitting_redirect(cmd, redirected)
    counts["twins"] += 1
    counts["opposed"] += int(t.mixed)
    counts["trusted_redirect_all_live"] += int(live(trusting) == 7)
    counts["preserved_twins"] += int(attachments(honest) == {0, 7})
    counts["redirected_unresolved"] += int(route_decision(honest, honest)[1] == "unresolved")
    assumed = forecast(check, cost(cmd, ALL_FACES), t.votes)
    scores.add("redirected", t, assumed)
    t.row.update(stable=log, twin=[redirected, sorted(attachments(honest)), assumed])


def transfer(t, counts, scores):
    # Each layout at a given port is physically pulsed once per world.
    # Cross the paired response panels, charging both probes every time.
    cmd = t.commands
    grid, cases = [], []
    charge = 2*cost(cmd, TASK)
    if not t.valid:
        for _ in product(LAYOUTS, repeat=2):
            counts["trials"] += 1
            scores.add("combined", t, (None, 0, "setup", None))
        return
    for slot in (0, 1):
        row = []
        for p in LAYOUTS:
            path = wires(p)
            obs, _ = t.probe(path, slot)
            options = family(cmd, {3: obs[3]})
            row.append((path, incident(p, 3), options, obs[3]))
        grid.append(row)
    for (pa, a, fa, _), (pb, b, fb, _) in product(*grid):
        counts["trials"] += 1
        counts["exact_both"] += int((live(fa), live(fb)) == (a, b))
        if a:
            counts["a_live"] += 1
            counts["first_at_a_misses_b"] += int(pb[first(live(fa))] != 0)
        picked, status = route_decision(fa, fb)
        outcome = evaluate(t, pa, pb, picked, charge, status)
        cases.append((picked, outcome))
        scores.add("combined", t, outcome)
        if not a or not b:
            scores.add("incomplete", t, outcome)
            continue
        counts["both_reachable"] += 1
        counts["both_contacted"] += int(picked is not None and pa[picked[0]] == pb[picked[1]] == 0)
        group = "common" if a & b else "composed"
        scores.add(group, t, outcome)
        if t.mixed:
            scores.add(group+"_mixed", t, outcome)
            scores.add("reachable_mixed", t, outcome)
    t.row.update(ports=[[r[3] for r in panel] for panel in grid], transfer_sha256=table_hash(cases))
