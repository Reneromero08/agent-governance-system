"""Make the Compass review tree. Run from THOUGHT/LAB using python3 -B -m _tools.compass_layout.

--write updates versioned chapter indexes, --install adds local directory shortcuts
and an Ubuntu Files view. --check verifies indexes, --check-local checks both.
Inputs are the existing offline catalog and its reviewed topic list. Nothing here
runs a study, moves evidence, changes permissions or rewrites a shortcut.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re

from _tools import compass_review as review

HOME = review.HOME
BROWSE = HOME / review.BROWSE
READERS = "self_expanding_compass"
STUDIES = ("01_Geometry", "02_Instruments", "03_Inquiry", "04_Phase",
           "05_Memory", "06_Cooperation")
CHAPTERS = (
    (12, "Failed_actions", "What can the observer learn from failure?"),
    (20, "New_experiments", "Can a discovery make another experiment possible?"),
    (34, "Language", "Can a learner change its language and questions?"),
    (56, "Search_and_memory", "Which observations should survive a failed search?"),
    (68, "Feedback", "When did the learner actually need feedback?"),
    (84, "Measurements", "Can one measurement enable another?"),
    (102, "CatOS", "What survives a real model handoff?"),
    (104, "Prediction", "Can it predict the effects of untried interventions?"),
)

# Reader topics describe the question asked. Directory names are the stable keys.
TOPICS = {
    "01_Observations": """
        learned_coordinates sessions acquiring_from_zero beyond_calibration
        calibrating_the_wall learning_the_objects learning_the_comparison
        learning_the_hidden_sources learning_to_compare_handles
        learning_to_correct_the_reading learning_to_distinguish
        learning_which_comparisons_count local_relations""".split(),
    "02_Questions": """
        asking_for_one_sign buying_only_what_matters changing_the_menu
        choosing_procedures discovering_a_cost_probe interacting_requests
        learning_to_build_questions learning_to_inquire learning_when_to_look
        learning_when_to_stop learning_which_question_to_ask pricing_a_measurement
        question_width value_of_a_trial""".split(),
    "03_Instruments": """
        combining_signs constructing_a_quotient constructing_a_sensor
        distinguishing_the_wall extending_the_probe joint_invention
        learning_to_choose_instruments learning_to_compose_proofs
        learning_to_invent_measurements learning_to_question_the_instrument
        order_of_a_probe widening_the_reader""".split(),
    "04_Phase_and_time": """
        choosing_which_symmetry_to_keep detecting_a_silent_change
        discovering_the_phase_law discovering_the_reset finding_the_reference
        inventing_a_reference learning_to_break_a_symmetry learning_to_test_its_clock
        learning_to_turn_the_frame questioning_the_clock""".split(),
    "05_Memory": """
        carrying_the_cut distinguishing_continuations generating_memory
        learning_the_horizon learning_what_must_be_known learning_what_to_preserve
        learning_what_to_remember pricing_the_lifetime remembering_evidence
        reusing_a_full_index timed_receipts""".split(),
    "06_Search": """
        growing_rules learning_edits learning_to_bound_search learning_to_escape
        learning_to_revise_strategy learning_when_to_change
        learning_which_change_to_make learning_while_serving paired_search replacement
        revising_the_learning_schedule search_policy""".split(),
    "07_Counterexamples": """
        challenging_consensus choosing_a_counterexample combining_contradictions
        disagreeing_rules generating_challengers generating_counterexamples
        generating_its_own_tests generating_refutations learning_from_contradictions
        learning_to_audit learning_to_question_agreement learning_to_reconsider
        learning_when_to_trust self_challenge""".split(),
    "08_Transfer_and_meaning": """
        joining_partial_answers joint_capacity learning_from_equivalent_worlds
        learning_from_failures learning_from_its_own_discoveries
        learning_which_failures_to_reuse outside_handoff recursive_semiosis
        revising_signs shared_measurements testing_the_second_question""".split(),
}


def catalog():
    page = review.PAGE.read_text(encoding="utf8")
    return json.loads(page.split('id="catalog">', 1)[1].split('</script>', 1)[0])


def coverage(expected, actual, what):
    mapped = Counter(actual)
    expected = set(expected)
    issues = sorted((set(mapped) ^ expected) | {k for k, n in mapped.items() if n != 1})
    if issues:
        raise ValueError(f"Unmapped, stale or duplicate {what}: {issues}")


def entry(folder, titles):
    for name in ("REPORT.md", "README.md"):
        path = folder + "/" + name
        if path in titles:
            return path, titles[path]
    if folder == READERS + "/sessions":
        return folder + "/relay.json", "Saved session before restarting"
    if folder == "knowability_bridge":
        return folder + "/", "Wave 49 to 51 audit scripts and results"
    raise ValueError("Missing chapter entry for " + folder)


def label(title):
    return re.sub(r"([\\|\[\]<>])", r"\\\1", title)


def link(page, caption, target):
    relative = Path(os.path.relpath(target, page.parent)).as_posix()
    return f"[{label(caption)}]({relative})"


def chapters(db):
    """Each gate occurs once, including the administrative stop with no report."""
    gates = {r["key"]: r for r in db["gates"] if r["key"].startswith(review.MAIN + "/")}
    seq = [f"{review.MAIN}/{i:03}" for i in range(1, CHAPTERS[-1][0] + 1)]
    coverage(gates, seq, "gates")
    start = 1
    for end, name, question in CHAPTERS:
        dest = BROWSE / "04_Gates" / f"{start:03}-{end:03}_{name}.md"
        lines = [f"# {question}", "",
                 f"[All chapters](README.md) / {review.MAIN} / {start:03} to {end:03}", "",
                 "Research-Gate: diagnostic index of past decisions. Review indicates eligibility at scoring time. "
                 "Follow the decision for the actual record.", "",
                 "| Gate | Report | Inspect | Decision |", "|---|---|---|---|"]
        for n in range(start, end + 1):
            row = gates[f"{review.MAIN}/{n:03}"]
            report = row["report"]
            title = (link(dest, db["titles"][report], HOME / report) if report
                     else "Interrupted before scoring")
            links = [link(dest, "Plan", review.gate.LAB / row["plan"])]
            if row["source"]:
                links.append(link(dest, "Code", HOME / row["source"]))
            if row["evidence"]:
                links.append(link(dest, "Evidence", review.gate.LAB / row["evidence"]))
            state = {review.gate.STOP: "Stop", review.gate.REVIEW: "Review"}[row["state"]]
            result = link(dest, state, review.gate.LAB / row["result"])
            lines.append(f"| {n:03} | {title} | {' / '.join(links)} | {result} |")
        yield dest, "\n".join(lines) + "\n"
        start = end + 1


def layout(db):
    """Only the versioned indexes need to be present for all links to work."""
    folders = {p.partition("/")[0] for p in db["files"] if p} - {review.BROWSE}
    groups = review.groups((HOME / "README.md").read_text(), folders)
    if groups != db["folders"]:
        raise ValueError("Refresh the offline catalog before updating the layout")
    roots = {p.name for p in HOME.iterdir() if p.is_dir() and not p.name.startswith((".", "__"))
             and p != BROWSE}
    coverage(roots, folders, "study folders")
    readers = {p.name for p in (HOME / READERS).iterdir()
               if p.is_dir() and not p.name.startswith((".", "__"))}
    coverage(readers, (x for v in TOPICS.values() for x in v), "reader folders")
    main, *areas, peers = groups.values()
    coverage(main, (READERS, review.REPORTS, "verification"), "core folders")
    pages = dict(chapters(db))
    shortcuts = {}

    def topic(directory, question, names, prefix=""):
        page = directory / "README.md"
        lines = ["# " + question, "", link(page, "Back to the Compass", BROWSE / "README.md"),
                 "", "| Open the study | Source folder |", "|---|---|"]
        for number, name in enumerate(names, 1):
            folder = prefix + name
            path, title = entry(folder, db["titles"])
            source = link(page, name, HOME / folder)
            lines.append(f"| {link(page, title, HOME / path)} | {source} |")
            shortcuts[directory / f"{number:02}_{name}"] = HOME / folder
        pages[page] = "\n".join(lines) + "\n"

    for d, title, names in zip(STUDIES, list(groups)[1:-1], areas, strict=True):
        topic(BROWSE / "02_Studies" / d, title, names)
    for name, dirs in TOPICS.items():
        topic(BROWSE / "03_Readers" / name, name[3:].replace("_", " "), dirs, READERS + "/")
    topic(BROWSE / "05_Parallel", "Parallel research and audits", peers)
    shortcuts[BROWSE / "01_Origins" / "01_verification"] = HOME / "verification"
    shortcuts[BROWSE / "01_Origins" / "02_Geometry_of_Knowability.pdf"] = (
        HOME / review.REPORTS / "Geometry_of_Knowability.pdf")
    shortcuts[BROWSE / "04_Gates" / "103_comparison.png"] = HOME / review.REPORTS / "section_evidence.png"
    shortcuts[BROWSE / "04_Gates" / "104_comparison.png"] = HOME / review.REPORTS / "register_chart.png"
    # Everything masked at the root has a direct route from the review tree.
    masks = folders | set("FOLLOWUP.md PROTOCOL.md RELATED_WORK.md access.py access_records.jsonl "
                          "access_results.json compass_eval.py compass_policy.py compass_world.py "
                          "records.jsonl results.json run.py test_compass.py".split())
    return pages, shortcuts, "".join(f"{x}\n" for x in sorted(masks))


def documents(pages, write=False):
    for path, text in pages.items():
        if path.is_symlink() or path.resolve() != path:
            raise ValueError(f"Redirected index: {path}")
        if path.is_file() and path.read_text(encoding="utf8") == text:
            continue
        if not write:
            raise ValueError(f"Missing or outdated chapter: {path}")
        if path.exists() and review.gate.git("status", "--porcelain", "--",
                                             str(path.relative_to(review.gate.LAB))):
            raise ValueError(f"Review local edits before regenerating {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf8")


def check_routes(mask):
    """Every hidden path needs a working link independent of local shortcuts."""
    reached = set()
    count = 0
    for page in BROWSE.rglob("*.md"):
        for href in re.findall(r"\]\(([^)]+)\)", page.read_text(encoding="utf8")):
            target = Path(os.path.normpath(page.parent / href.partition("#")[0]))
            if not target.is_relative_to(review.gate.LAB) or not target.exists():
                raise ValueError(f"Bad destination in {page}: {href}")
            if target.is_relative_to(HOME) and target != HOME:
                reached.add(target.relative_to(HOME).parts[0])
            count += 1
    missing = set(mask.splitlines()) - reached
    if missing:
        raise ValueError(f"No route to: {sorted(missing)}")
    return count


def local(shortcuts, mask, install=False):
    """No replacement, no absolute shortcuts, no masking until all targets verify."""
    hidden = HOME / ".hidden"
    if hidden.is_symlink() or (hidden.exists() and hidden.read_text() != mask):
        raise ValueError(f"Existing Files preferences differ, leaving {hidden} alone")
    missing = []
    for alias, target in shortcuts.items():
        if not alias.parent.is_dir() or alias.parent.resolve() != alias.parent:
            raise ValueError(f"Bad chapter: {alias.parent}")
        if not target.is_relative_to(HOME) or target.resolve(strict=True) != target:
            raise ValueError(f"Bad target: {target}")
        value = Path(os.path.relpath(target, alias.parent))
        if alias.is_symlink():
            if alias.readlink() != value or not alias.samefile(target):
                raise ValueError(f"Unexpected shortcut: {alias}")
        elif alias.exists() or not install:
            raise ValueError(f"Missing or occupied shortcut: {alias}")
        else:
            missing.append((alias, value))
    for alias, value in missing:
        alias.symlink_to(value)
    if not hidden.exists():
        if not install:
            raise ValueError("Missing Ubuntu Files layout")
        with hidden.open("x", encoding="utf8") as out:
            out.write(mask)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ("write", "install", "check", "check-local"):
        mode.add_argument("--" + name, action="store_true")
    args = parser.parse_args()
    pages, shortcuts, mask = layout(catalog())
    documents(pages, args.write)
    print(f"{check_routes(mask)} working links, {len(pages)} chapter indexes, "
          f"{sum(map(len, TOPICS.values()))} reader folders, "
          f"{CHAPTERS[-1][0]} counterfactual gates")
    if args.install or args.check_local:
        local(shortcuts, mask, args.install)
        if args.install:
            local(shortcuts, mask)
        print(f"{len(shortcuts)} local shortcuts verified in {BROWSE}")


if __name__ == "__main__":
    main()
