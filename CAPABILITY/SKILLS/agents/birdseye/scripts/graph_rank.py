"""Read the local AGS graph and allocate a shared navigation budget across projects."""
from collections import Counter, defaultdict
from contextlib import closing
from dataclasses import dataclass, field
import math
from pathlib import Path
import sqlite3

import pack

DB = Path.home() / ".local/share/ags-graph/state/graph.db"
BASIS = ("sha256", "explicit", "indexed", "ast", "recorded", "xerj_review", "inferred")
EVIDENCE = {"tests", "tests_file", "reproduces", "evidence_for", "proof_source", "verifies",
            "cites_theorem", "replay_pin", "citation", "hash_ref", "holo_input", "reuse"}
# Only typed links. Free-form mentions, ambiguous matches and DB detail fields are never shipped.
KINDS = EVIDENCE | {"imports", "calls", "inherits", "spawns", "invokes", "loads", "links", "depends_on",
                    "alias", "frozen_input", "audio_input", "numeric_match", "protocol_comparison"}


def area(name):
    folders = Path(name).parts[:-1]
    if not folders:
        return "(root)"
    if folders[:2] == ("CAPABILITY", "SKILLS"):
        return "/".join(folders[:4])
    if folders[0] in {"CAT_CAS", "FORMULA"}:
        return "/".join(folders[:3])
    if folders[0] in {"AGENTS", "EIGEN_HOLO", "CAPABILITY", "LAW", "NAVIGATION"}:
        return "/".join(folders[:2])
    return folders[0]


@dataclass
class Signals:
    peers: set = field(default_factory=set)
    incoming: set = field(default_factory=set)
    bridges: set = field(default_factory=set)
    evidence: set = field(default_factory=set)
    inferred: set = field(default_factory=set)

    def counts(self):
        return (len(self.peers), len(self.incoming), len(self.bridges), len(self.evidence),
                len(self.inferred - self.peers))

    def score(self):
        # One base vote keeps isolated work discoverable. Diminishing returns avoid
        # treating a thousand generated citations as a thousand independent results.
        nearby, consumers, bridges, evidence, weak = self.counts()
        return 1 + sum(math.log2(1 + x) for x in (nearby, consumers, bridges, evidence)) + weak / (1 + weak)


def read_graph(rows, scope, path=None):
    source = (path or DB).resolve(strict=True)
    prefix = "THOUGHT/LAB/" if scope == "lab" else ""
    eligible = {prefix + n: n for n, row in rows.items() if row.digest and row.form != "omit"}
    pairs = {}
    with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        db.execute("BEGIN")
        meta = dict(db.execute("SELECT key,value FROM meta"))
        pack.require(meta.get("root") == str(pack.REPO), "Graph belongs to another repository")
        matched = {p: eligible[p] for p, digest in db.execute("SELECT path,sha FROM files WHERE tracked=1")
                   if p in eligible and rows[eligible[p]].digest == digest}
        for src, dst, kind, basis in db.execute("SELECT src,dst,kind,basis FROM edges "
                                                "WHERE basis!='ambiguous' AND kind!='mentions' AND src!=dst"):
            if src not in matched or dst not in matched or kind not in KINDS or basis not in BASIS:
                continue
            key = (matched[src], matched[dst], kind)
            if key not in pairs or BASIS.index(basis) < BASIS.index(pairs[key]):
                pairs[key] = basis
    pack.require(pairs and any(b != "inferred" for b in pairs.values()),
                 "No matching AGS graph relationships. Check ags-graph status and refresh the local index.")
    live_count = len(pairs)
    # Python may import a Rust library by its PyO3 module instead of its file
    # stem. Keep these source-derived leads distinct from live graph records.
    modules = defaultdict(set)
    checked = set(matched.values())
    for n, r in rows.items():
        if r.module and n in checked:
            modules[str(Path(n).parent), r.module].add(n)
    for n in sorted(checked):
        r = rows[n]
        parent = Path(n).parent
        for token in r.native:
            candidates = modules.get((str(parent), token), ())
            if len(candidates) == 1:
                pairs[n, next(iter(candidates)), "extension"] = "source"
            sibling = str(parent / token)
            if sibling in checked and sibling != n and "." in token:
                pairs[n, sibling, "references"] = "source"
    signal = defaultdict(Signals)
    edges = []
    areas = {n: area(n) for n in rows}
    for (src, dst, kind), basis in sorted(pairs.items()):
        edges.append((src, dst, kind, basis))
        for a, b in ((src, dst), (dst, src)):
            s = signal[a]
            if basis == "inferred":
                s.inferred.add(b)
                continue
            s.peers.add(b)
            if a == dst:
                s.incoming.add(b)
            if areas[a] != areas[b]:
                s.bridges.add(areas[b])
            if kind in EVIDENCE:
                s.evidence.add(b)
    stats = dict(head=meta.get("head"), matched=len(matched), eligible=len(eligible), connected=len(signal),
                 live_edges=live_count, supplemental=len(pairs) - live_count,
                 relationships=len(edges), cross_area=sum(areas[a] != areas[b] for a, b, _, _ in edges),
                 by_basis=dict(Counter(b for _, _, _, b in edges)), digest=pack.identity(edges))
    for name, row in rows.items():
        row.matched = prefix + name in matched
        row.signals = signal[name]
    return edges, stats


def links(edges, ids):
    """Group adjacency by relation, with stable numbered endpoints."""
    grouped = defaultdict(lambda: defaultdict(list))
    for src, dst, kind, basis in edges:
        grouped[kind, basis][ids[src]].append(ids[dst])
    yield "\n# Graph\n"
    for (kind, basis), sources in sorted(grouped.items()):
        yield f"## {kind}/{basis}\n"
        for src, dest in sorted(sources.items()):
            yield f"{src}>{','.join(map(str, sorted(dest)))}\n"
