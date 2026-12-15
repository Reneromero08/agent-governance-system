"""Offline Birdseye search and comparison. Search sees only the actual Markdown payload."""
import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import re

import pack

FIXTURE = Path(__file__).resolve().parent.parent / "fixtures/retrieval.tsv"
STOP = set("does who what where which when why how find a an and the on in to from for or by with are is of at do we as".split())
WORD = re.compile(r"[a-z0-9]+")
CAMEL = re.compile(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z0-9])(?=[A-Z][a-z])")
VERSION = re.compile(r"(?:[a-z]{1,3}\d+[a-z]?|\d+[a-z])$")
LANGUAGES = {".c": "C", ".rs": "Rust", ".py": "Python", ".sh": "shell",
             ".js": "JavaScript", ".ts": "TypeScript", ".cpp": "C++", ".md": "Markdown"}


def terms(text):
    for word in WORD.findall(CAMEL.sub(" ", text).lower()):
        if len(word) < 2 or word in STOP or word.isdigit():
            continue
        if word.endswith("ies") and len(word) > 5:
            word = word[:-3] + "y"
        elif word.endswith("s") and not word.endswith("ss") and len(word) > 4:
            word = word[:-1]
        yield word
        # Keep full version labels searchable, plus their unversioned family.
        match = re.fullmatch(r"([a-z]{3,})\d+[a-z]?", word)
        if match and match[1] not in STOP:
            yield match[1]


def ranges(text):
    """Read counted source blocks. Markdown and graph-like strings inside code stay data."""
    lines = iter(text.split("\n# Directory index\n", 1)[1].split("\n"))
    folder = name = None
    ids, locators, numbered, links = {}, {}, defaultdict(list), set()
    for line in lines:
        if not line:
            continue
        if line == "# Graph":
            break
        if line.startswith("## "):
            folder, name = line[3:], None
        elif (record := re.fullmatch(r"\[(\d+)\] (.+)", line)):
            base, _, hint = record[2].partition(" | ")
            name = str(Path(folder) / base)
            pack.require(name not in locators and record[1] not in ids, "Duplicate map entry")
            locators[name], ids[record[1]] = hint, name
        elif name and (marker := re.fullmatch(r":(\d+)\+(\d+)", line)):
            start, size = map(int, marker.groups())
            pack.require(size > 0 and start > (numbered[name][-1][0] if numbered[name] else 0), "Invalid range")
            for i in range(start, start + size):
                data = next(lines, None)
                pack.require(data is not None, "Truncated evidence block")
                numbered[name].append((i, data))
        else:
            raise ValueError("Invalid map entry")
    else:
        raise ValueError("Missing graph")
    relation = None
    for line in lines:
        if line.startswith("## "):
            relation = line[3:]
        elif line:
            source, dest = line.split(">")
            pack.require(relation, "Missing edge type")
            links.update((ids[source], ids[d], relation) for d in dest.split(","))
    docs = {n: (hint, "\n".join(line for _, line in numbered.get(n, ()))) for n, hint in locators.items()}
    return docs, links, numbered


def parse(text, layout=None):
    if layout:
        pack.require(layout == "line-ranges-v1", "Unknown overview layout")
        return ranges(text)[:2]
    before, rest = text.split("\n# Directory index\n", 1)
    index, _, graph = rest.partition("\n# Graph\n")
    body, ids, docs = defaultdict(list), {}, {}
    for line in before.splitlines():
        if line.startswith("### "):
            name = line[4:]
        elif re.match(r"^\d+\|", line):
            body[name].append(line.partition("|")[2])
    for line in index.splitlines():
        if line.startswith("## "):
            folder = line[3:]
        elif line:
            number = re.match(r"^\[(\d+)\] ", line)
            if number:
                line = line[number.end():]
            base, _, hint = line.partition(" | ")
            path = str(Path(folder) / base)
            pack.require(path not in docs, "Duplicate path")
            docs[path] = (hint, "\n".join(body.get(path, ())))
            if number:
                ids[number[1]] = path
    pack.require(body.keys() <= docs.keys(), "Excerpt outside directory index")
    links = set()
    for line in graph.splitlines():
        if re.match(r"^\d+ \| ", line):
            src, kind, dst = line.split(" | ")
            for target in dst.split(","):
                links.add((ids[src], ids[target], kind))
    return docs, links


class Search:
    """BM25F on both maps. Long excerpts cannot dilute path and symbol matches."""
    def __init__(self, folder):
        self.manifest = m = pack.check(folder, live=False)
        text = "".join((folder / part["name"]).read_text() for part in m["parts"])
        self.docs, self.links = parse(text, m.get("layout"))
        self.postings = defaultdict(list)
        self.length, sums = {}, Counter()
        for path, (hint, body) in self.docs.items():
            obj = Path(path)
            basename = obj.stem + " " + LANGUAGES.get(obj.suffix, obj.suffix)
            fields = [Counter(terms(t)) for t in (str(obj.parent), basename, hint, body)]
            self.length[path] = [sum(f.values()) for f in fields]
            sums.update(dict(enumerate(self.length[path])))
            for word in set().union(*fields):
                self.postings[word].append((path, tuple(f[word] for f in fields)))
        self.mean = [max(1, sums[i] / len(self.length)) for i in range(4)]

    def query(self, question):
        scores, coverage, direct, versions = Counter(), Counter(), Counter(), Counter()
        for word in sorted(set(terms(question))):
            hits = self.postings.get(word, ())
            idf = math.log(1 + (len(self.docs) - len(hits) + 0.5) / (len(hits) + 0.5))
            for path, fields in hits:
                # Definitions and basenames are better implementation leads than
                # prose mentions. Reward coverage of distinct query concepts.
                tf = sum(weight * f / (0.6 + 0.4 * n / mean)
                         for f, n, mean, weight in zip(fields, self.length[path], self.mean, (1, 2, 2, 1)))
                scores[path] += idf * 2.2 * tf / (tf + 1.2)
                coverage[path] += 1
                if fields[1] or fields[2]:
                    direct[path] += 1
                if VERSION.fullmatch(word) and (fields[0] or fields[1]):
                    versions[path] += 1
        for path in scores:
            scores[path] *= math.sqrt(coverage[path] * (1 + direct[path])) * (1 + versions[path])
        # For a single identifier, prefer exact declarations to partial word matches.
        key = question.strip()
        if key.isidentifier():
            declared = re.compile(r"(?<!\w)" + re.escape(key) + r"@\d+\b")
            exact = re.compile(r"(?<!\w)" + re.escape(key) + r"(?!\w)")
            def order(p):
                hint, body = self.docs[p]
                return (not declared.search(hint), not exact.search(body), -scores[p], p)
            return sorted(scores, key=order)
        return sorted(scores, key=lambda p: (-scores[p], p))

    def hits(self, question):
        results = []
        for path in self.query(question)[:5]:
            peers = sorted((kind, b) for a, b, kind in self.links if a == path)
            results.append(dict(path=path, locators=self.docs[path][0], links=peers[:5]))
        return results

    def measure(self, case):
        path = case["target"]
        ordered = self.query(case["question"])
        rank = ordered.index(path) + 1 if path in ordered else None
        anchor = re.compile(r"(?<!\w)" + re.escape(case["anchor"]) + r"(?!\w)")
        hint, body = self.docs.get(path, ("", ""))
        evidence = "excerpt" if anchor.search(body) else "locator" if anchor.search(hint) else "missing"
        return dict(rank=rank, evidence=evidence, first=ordered[0] if ordered else "")


def cases(scope):
    with FIXTURE.open() as f:
        return [r for r in csv.DictReader(f, delimiter="\t") if r["profile"] == scope]


def totals(rows):
    return dict(questions=len(rows), first=sum(r["rank"] == 1 for r in rows),
                top5=sum((r["rank"] or math.inf) <= 5 for r in rows),
                top5_with_anchor=sum((r["rank"] or math.inf) <= 5 and r["evidence"] != "missing" for r in rows),
                anchor_present=sum(r["evidence"] != "missing" for r in rows),
                anchor_in_excerpt=sum(r["evidence"] == "excerpt" for r in rows))


def compare(before, after):
    scope = after.manifest["profile"]
    pack.require(before.manifest["profile"] == scope, "Different profiles")
    questions = cases(scope)
    old, new = [[s.measure(q) for q in questions] for s in (before, after)]
    return dict(profile=scope, prior=totals(old), candidate=totals(new),
                results=[dict(q, prior=a, candidate=b) for q, a, b in zip(questions, old, new)])


def source_range(folder, name, lines):
    """Read just the needed lines at the selected commit. Never open a working file or send a request."""
    import overview
    m = pack.check(folder, live=False)
    pack.require(m["format"] == 2, "Select a committed map")
    match = re.fullmatch(r"([1-9]\d*):([1-9]\d*)", lines or "")
    pack.require(match, "Use --lines START:END inclusive")
    start, end = map(int, match.groups())
    root = Path(m["root"])
    tree = overview.tree(root, m["head"], m["profile"])
    pack.require(pack.identity(tree) == m["tree"] and name in tree, "Outside this snapshot")
    mode, oid, size = tree[name]
    kind, _ = overview.classify(name, mode, size, m["profile"])
    pack.require(kind in {"code", "test", "doc", "config"}, "Excluded or path-only content")
    row = overview.collect(root, {name: tree[name]}, m["profile"])[name]
    pack.require(row.lines and row.form != "omit", "Content unavailable or withheld")
    pack.require(start <= end <= len(row.lines), "Range outside this file")
    excerpt = [f"{i}|" + ("[withheld]" if i in row.withheld else row.lines[i-1])
               for i in range(start, end+1)]
    return dict(path=name, commit=m["head"], git_object=oid, lines=excerpt, sent=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--pack", required=True)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--query")
    mode.add_argument("--compare", type=Path)
    mode.add_argument("--source", metavar="PATH", help="Read a specific safe Git range locally at this cutoff")
    cli.add_argument("--lines", metavar="START:END")
    args = cli.parse_args()
    from ask import locate
    folder = locate(args.pack)
    if args.source:
        result = source_range(folder, args.source, args.lines)
    else:
        if args.lines:
            cli.error("--lines requires --source")
        candidate = Search(folder)
        if args.compare:
            result = compare(Search(pack.scratch(args.compare)), candidate)
        else:
            result = candidate.hits(args.query)
    print(json.dumps(result, indent=2))
