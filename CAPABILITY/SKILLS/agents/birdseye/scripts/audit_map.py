"""Compare two local navigation maps. Git supplies the answer key only, never the search index."""
import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
import re
import subprocess

import graph_rank
import overview
import pack
import retrieval


def ledger(folder):
    with (folder / "COVERAGE.tsv").open() as f:
        return {r["path"]: r for r in csv.DictReader(f, delimiter="\t")}


def quoted_lines(folder, m):
    if m.get("layout"):
        text = "".join((folder / p["name"]).read_text() for p in m["parts"])
        return retrieval.ranges(text)[2]
    quotes = defaultdict(list)
    for part in m["parts"]:
        for line in (folder / part["name"]).read_text().splitlines():
            if line.startswith("### "):
                section = line[4:]
            elif re.match(r"^\d+\|", line):
                number, content = line.split("|", 1)
                quotes[section].append((int(number), content))
    return quotes


def span_comparison(name, lines, spans, prior, current, totals, focused):
    # Compare equal Git blobs. A clipped quote never counts as a complete line.
    old_numbers = {i for i, text in prior if 0 < i <= len(lines) and lines[i-1].rstrip() == text.rstrip()}
    new_numbers = {i for i, _ in current}
    for record in spans:
        a, b = int(record["start"]), int(record["end"])
        pack.require(0 < a < b <= len(lines), "Invalid function span")
        needed = {i for i in range(a, b + 1) if lines[i-1].strip()}
        previous = needed <= old_numbers
        present = needed <= new_numbers
        pack.require(present == bool(int(record["complete"])), f"Incorrect completeness flag for {name}:{a}")
        sets = ["All multi-line definitions"]
        if int(record["callers"]):
            sets.append("Called from another file")
            if not focused:
                sets.append("Called, excluding priority files")
        if int(record["external"]):
            sets.append("Called across areas")
        for label in sets:
            totals[label].update(total=1, prior=previous, current=present,
                                 gained=present and not previous, lost=previous and not present)


def independent_checks(folder, search, baseline, comparison=None):
    m = search.manifest
    root = Path(m["root"])
    inventory = overview.tree(root, m["head"], m["profile"])
    rows, old = ledger(folder), ledger(baseline)
    pack.require(set(rows) == set(inventory) and pack.identity(inventory) == m["tree"], "Tree mismatch")
    pack.require(set(search.docs) == {n for n, r in rows.items() if r["form"] != "omit"}, "Index mismatch")
    check = {q["target"]: q["anchor"] for q in retrieval.cases(m["profile"])}
    quotes = quoted_lines(folder, m)
    spans = defaultdict(list)
    if comparison is not None and "DEFINITIONS.tsv" in m["reports"]:
        prior = quoted_lines(baseline, pack.check(baseline, live=False))
        with (folder / "DEFINITIONS.tsv").open() as stream:
            for record in csv.DictReader(stream, delimiter="\t"):
                spans[record["path"]].append(record)
        pack.require(sum(map(len, spans.values())) == m["graph"]["evidence"]["units"], "Missing definition ranges")
    pack.require(set(quotes) == {n for n, r in rows.items() if r["form"] == "excerpt"}, "Excerpt mismatch")
    symbols, imports = defaultdict(set), set()
    with subprocess.Popen(["git", "-C", root, "cat-file", "--batch"],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        for n, row in rows.items():
            mode, oid, size = inventory[n]
            pack.require(oid == row["git_object"], "Ledger object mismatch")
            if n not in search.docs or row["reason"].startswith("content withheld") or row["kind"] in {"evidence", "control"}:
                continue
            pack.require(mode in ("100644", "100755") and Path(n).name.lower() != "agents.md", "Invalid source")
            if not (n.endswith(".py") or n in quotes or n in check or n in spans):
                continue
            text = overview.read_blob(proc, oid, size).decode()
            lines = text.splitlines()
            for i, quoted in quotes.get(n, ()):
                original = lines[i-1]
                if not m.get("layout"):
                    original = original.rstrip()
                    original = original[:240] + ("\u2026" if len(original) > 240 else "")
                pack.require(quoted == original, f"Excerpt mismatch {n} at {i}")
            unchanged = old.get(n, {}).get("git_object") == oid
            if n in spans and unchanged:
                span_comparison(n, lines, spans[n], prior.get(n, ()), quotes.get(n, ()), comparison, n in m["focus"])
            if n in m.get("focus", ()):
                expected = {i for i, line in enumerate(lines, 1) if not overview.LOCAL.search(line)}
                pack.require(expected == {i for i, _ in quotes[n]}, f"Incomplete requested source {n}")
            if n in check:
                pack.require(check[n] in text and unchanged, f"Revalidate benchmark target {n}")
                del check[n]
                continue
            if not unchanged or not n.endswith(".py") or row["kind"] != "code":
                continue
            # One test per area, chosen by hash AFTER building. Public definitions
            # only, excluding shared names, test files and the development targets.
            for symbol in re.findall(r"^(?:async )?(?:def|class) ([a-zA-Z]\w*)\b", text, re.M):
                if len(set(retrieval.terms(symbol))) >= 2:
                    symbols[symbol].add(n)
            # Check unambiguous, fully qualified repository or sibling imports.
            for mod in re.findall(r"^from (\.?(?:\w+\.)*\w+) import ", text, re.M):
                path = Path(n).parent if mod.startswith(".") else Path(".")
                dst = str(path / (mod.lstrip(".").replace(".", "/") + ".py"))
                if dst != n and dst in search.docs and (mod.startswith(".") or "." in mod):
                    imports.add((n, dst))
        proc.stdin.close()
        pack.require(proc.wait() == 0 and not check, "Incomplete independent verification")
    samples = {}
    for symbol, owners in symbols.items():
        if len(owners) == 1:
            n, = owners
            area = graph_rank.area(n)
            key = (pack.sha((n + "/" + symbol).encode()), n, symbol)
            samples[area] = min(samples.get(area, key), key)
    cases = [dict(question=s, target=n, anchor=s) for _, n, s in sorted(samples.values())]
    typed = {(a, b) for a, b, k in search.links if k.startswith("imports/")}
    return cases, imports, imports & typed, sum(map(len, quotes.values()))


def generate(folder, baseline):
    after = retrieval.Search(folder)
    before = retrieval.Search(baseline)
    benchmark = retrieval.compare(before, after)
    comparison = defaultdict(Counter)
    probes, imports, found, lines = independent_checks(folder, after, baseline, comparison)
    sample = [dict(q, prior=before.measure(q), candidate=after.measure(q)) for q in probes]
    m = after.manifest
    pack.require(len(after.links) == m["graph"]["relationships"], "Missing or extra graph edges")
    report = [f"# {m['profile'].upper()} local retrieval audit\n",
              f"Candidate \x60{m['id']}\x60 at \x60{m['head']}\x60. "
              f"Prior map \x60{before.manifest['id']}\x60 at \x60{before.manifest['head']}\x60.\n",
              "The same local BM25F search reads only the Markdown parts in both cases. Names, directories, "
              "locators and excerpts are searchable. Edges are checked separately. Git and the ledger are "
              "used only to verify targets, excerpt lines and score answers. No model was queried.\n",
              f"Verified {lines:,} numbered lines and {len(after.links):,} typed links with resolvable endpoints. "
              f"The map contains {len(found):,} of {len(imports):,} independently identified Python import pairs "
              "from unchanged non-probe implementation modules. This check covers simple module paths and "
              "sibling imports. It does not measure runtime resolution.\n",
              "| Set | Map | Questions | First | Top 5 | Top 5 with anchor | Anchor in excerpt |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for label, cases in (("Development", benchmark["results"]), ("Symbol sample", sample)):
        for version in ("prior", "candidate"):
            r = retrieval.totals([q[version] for q in cases])
            report.append(f"| {label} | {version} | {len(cases)} | {r['first']} | {r['top5']} | "
                          f"{r['top5_with_anchor']} | {r['anchor_in_excerpt']} |")
    report += ["\nAn anchor is the requested symbol or heading on the expected path. Locators count for navigation. "
               "An excerpt hit only means the anchor text appears in quoted lines. "
               "The development queries informed search tuning. The separate sample uses one lowest-hash "
               "multiword Python definition per represented area, unique among unchanged implementation files "
               "outside the development targets. This measures exact lookup, not semantic reasoning.\n"]
    if comparison:
        report += ["## Whole implementations on identical source revisions\n",
                   "Both packs are measured against the same candidate definition spans on unchanged Git blobs. "
                   "All nonblank lines must be present in the actual supplied text, ignoring trailing whitespace. "
                   "Clipped lines, locators, aliases and inferred calls receive no credit. Gains and losses count "
                   "individual definitions. This measures available evidence, not model comprehension.\n",
                   "| Subset | Eligible | Prior | Candidate | Gained | Lost |", "|---|---:|---:|---:|---:|"]
        for name, c in comparison.items():
            report.append(f"| {name} | {c['total']:,} | {c['prior']:,} | {c['current']:,} | "
                          f"{c['gained']:,} | {c['lost']:,} |")
        report.append("")
    for label, cases in (("Development questions", benchmark["results"]), ("Independent symbol sample", sample)):
        report += [f"## {label}\n", "| Query | Expected path and anchor | Prior rank | New rank | New evidence |",
                   "|---|---|---:|---:|---|"]
        for q in cases:
            report.append(f"| {q['question']} | \x60{q['target']}\x60 \x60{q['anchor']}\x60 | "
                          f"{q['prior']['rank'] or '-'} | {q['candidate']['rank'] or '-'} | "
                          f"{q['candidate']['evidence']} |")
        report.append("")
    if imports - found:
        report += ["## Import pairs to review\n"]
        report.extend(f"- \x60{a}\x60 to \x60{b}\x60" for a, b in sorted(imports - found))
    return "\n".join(report) + "\n"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pack", required=True)
    cli.add_argument("--compare", required=True, type=Path)
    cli.add_argument("--save", action="store_true", help="Create a new RETRIEVAL.md next to the map")
    args = cli.parse_args()
    from ask import locate
    folder = locate(args.pack)
    text = generate(folder, pack.scratch(args.compare))
    if args.save:
        writer = pack.output_writer(folder)
        with writer.open_auto(folder / "RETRIEVAL.md", "x") as f:
            f.write(text)
    else:
        print(text)
