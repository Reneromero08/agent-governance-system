"""Cross-project discovery. Keep hypotheses separate from dependency edges."""
import ast
from collections import defaultdict
import hashlib
from pathlib import Path
import re


LAB = Path("THOUGHT/LAB")
COMPASS = LAB / "CAT_CAS/active/birth_of_a_compass"
MERA = LAB / "CAT_CAS/4_holographic/33_mera_compression"
PIPELINE = LAB / "EIGEN_HOLO/holo/weights/pipeline"
OVERLAP = PIPELINE / "02_wormhole/2_subspace_overlap.py"
WALSH = PIPELINE / "01_distill/holographic_cybernetic_engine.py"
WORKED = (
    (COMPASS / "studies/cooperation/fault_depth/synthesis.py", OVERLAP, "MERA", "XOR-align question spaces", "fault"),
    (COMPASS / "studies/cooperation/joint_sampling/geometry.py", WALSH, "EIGEN_HOLO", "use Walsh products for shared seeds", "joint"),
)
SCHEMA = """
CREATE TABLE signals(path TEXT, name TEXT, line INTEGER,
                     PRIMARY KEY(path,name)) WITHOUT ROWID;
CREATE INDEX signal_names ON signals(name);
"""
SOURCE = {".py", ".lean", ".c", ".cpp", ".h", ".rs", ".cu"}
# These reports and drivers live beside the graph tools for historical reasons.
# Opt in by exact path so maintenance, tests and generated records stay out.
STUDIES = {
    "CLOCK_SPECTRUM": ("clock_spectrum.py",),
    "COMPASS_COMPRESSION": ("compass_compression.py",),
    "DECISION_MEMORY": ("decision_memory.py", "DecisionMemory.lean", "memory_basis.py"),
    "DECISION_PROBE": ("decision_probe.py",),
    "FRONTIER_CONNECTIONS": ("draw_ten.py", "panel_overlap.py"),
    "HANDOFF": ("handoff_study.py",),
    "OBSERVABILITY": ("observability_study.py",),
    "PACKING_TRANSFER": ("packing_transfer.py",),
    "SPARSE_TRANSFER": ("sparse_transfer.py",),
}
STUDY_FILES = {LAB / "_refactor" / name for title, drivers in STUDIES.items()
               for name in (title + ".md", *drivers)}
# Method names and operations, including different spellings in different lanes.
TERMS = {
    "walsh": r"walsh|hadamard_(?:transform|matrix)|scipy\.linalg_import_hadamard|fwht", "xor": r"xor|bitwise_xor",
    "parity": r"parity|even_parity|odd_parity", "popcount": r"popcount|bit_count",
    "shift": r"shift(?:ed|s)?|translations?|offsets?", "joint": r"joint|coupling|marginals?",
    "binary": r"binary|bitsets?|bitmask[s]?", "gf2": r"gf_?2|zmod\s+2",
    "pivot": r"pivots?", "divisibility": r"gcd|trailing_zeros|bit_length|padicvalnat",
    "hypotheses": r"hypothes[ie]s|survivors?", "permutation": r"permutations?|permute",
    "overlap": r"subspace_overlap|principal_angles?|grassmann_distance",
    "participation": r"participation_ratio",
    "svd": r"svd(?:vals|_lowrank)?|singular_values?", "rank": r"low_rank|rank_k|truncated_svd",
    "orthogonal": r"orthogon(?:al|ality)|orthonormal|gram_schmidt",
    "spectrum": r"eigenvalues?|eigenvectors?|eigh|eigvalsh|spectral",
    "fourier": r"fft|ifft|rfft|fourier|dft|ntt", "convolution": r"convol(?:ve|ution)",
    "measurement_compression": r"measurement_compression|sufficient_statistics?|projection_boundary",
    "circulant": r"circulant|toeplitz|cyclic_shift", "projection": r"projectors?|projections?",
    "sparse": r"sparse|sparsity", "quantization": r"quantiz(?:e|ed|ation)|int4|int8",
    "residual": r"residuals?|error_feedback", "entropy": r"entropy|mutual_information",
    "hamming": r"hamming|bit_flips?", "syndrome": r"syndromes?|error_correcting",
    "uncompute": r"uncomput(?:e|ing|ation)|bennett", "reversible": r"reversib(?:le|ility)",
    "ancilla": r"ancilla[s]?|borrowed_bits?", "replay": r"checkpointing|recomputation",
    "modular": r"zmod|modulus|modular", "polynomial": r"polynomials?|multilinear",
    "interpolate": r"lagrange|interpolat(?:e|ion)", "determinant": r"determinant|slogdet",
    "matching": r"bipartite|perfect_matching", "walk": r"random_walk|markov",
    "cover": r"hitting_sets?|set_cover", "sat": r"cnf|3sat|dpll",
    "minimax": r"minimax|adversarial", "bounds": r"lower_bound|upper_bound",
    "likelihood": r"likelihood_ratio", "threshold": r"threshold",
    # Also recognize the weighted score Gram matrix in calibrated detectors.
    "fisher": r"fisher_(?:information|matrix|metric)|score\.t_*@_*\(_*p\[:,_*none\]_*\*_*score_*\)",
    "identifiability": r"identifiability|identifiable|missing_directions|full_rank_(?:actions?|interventions?)",
    "sensor": r"sensor_channels?|response_law",
    "phase_loss": r"phase_channel_is_absent|discarded_phase|phase_loss|loss_of_phase",
    "bispectrum": r"bispectr(?:um|al|a)|triple_correlations?",
    "phase_recovery": r"phase_(?:recovery|retrieval|estimat(?:e|ion))",
    "autocorrelation": r"auto_?correlations?|cyclic_pair_counts?",
    "orbit": r"orbits?|dihedral",
    "codebook": r"code_?books?|(?<=orbit_)alphabet|packet_alphabet|def_alphabet\(",
    "neighborhoods": r"neighbou?rhoods?", "unanimity": r"unanimous|unanimity",
}
PATTERN = re.compile(r"(?<![a-z0-9])(?:" + "|".join(
    f"(?P<{name}>{regex})" for name, regex in TERMS.items()) + r")(?![a-z0-9])")


def project(path):
    """Keep the parent project available for broad searches and wrapper detection."""
    p = path.parent
    if not p.is_relative_to(LAB):
        return Path(*p.parts[:2])
    parts = p.relative_to(LAB).parts
    depth = 1
    if parts[:1] in (("CAT_CAS",), ("FORMULA",), ("AGENTS",)):
        depth = 2
        if len(parts) > 1 and (parts[1] in ("active", "baselines") or parts[1][0].isdigit()):
            depth = 3
    return LAB.joinpath(*parts[:depth])


def experiment(path):
    """Split only the first folder below Compass. Nested files share their lane."""
    parent = project(path)
    if parent == COMPASS and path.parent != parent:
        return parent / path.relative_to(parent).parts[0]
    return parent


def eligible(path):
    if path in STUDY_FILES:
        return True
    if path.suffix not in SOURCE | {".md"} or path.name in {"AGENTS.md", "CHANGELOG.md"}:
        return False
    return not any(part.startswith(".") or part in {
        "_refactor", "_archive", "archive", "generated_source", "node_modules", "vendor",
    } for part in path.parts)


def python_signals(tree, hits):
    """Collect structural evidence separately from words in console output."""
    output = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = node.func
            if ((isinstance(name, ast.Name) and name.id == "print") or
                    (isinstance(name, ast.Attribute) and name.attr in
                     {"debug", "info", "warning", "error", "critical", "exception"})):
                output.update(range(node.lineno, node.end_lineno + 1))
            if (isinstance(name, ast.Attribute) and name.attr == "roll" and
                    isinstance(name.value, ast.Name) and name.value.id in {"np", "numpy", "torch"}):
                hits.setdefault("shift", node.lineno)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitXor):
            hits["xor"] = min(node.lineno, hits.get("xor", node.lineno))
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.end_lineno - node.lineno >= 14:
            # Keep signatures, names, docstrings and constants. Comments and spacing can vary.
            fingerprint = hashlib.sha256(ast.dump(node).encode()).hexdigest()
            hits.setdefault(f"function:{fingerprint}:{node.name}", node.lineno)
    return output


def link_functions(db):
    """Materialize symmetric matches without treating them as runtime dependencies."""
    # Keep CLI boilerplate and whole-file copies in explicit discovery. A single
    # shared validation template can otherwise form hundreds of trace edges.
    db.execute("DELETE FROM edges WHERE kind='reuse' AND basis='ast'")
    rows = db.execute("""SELECT a.path,b.path,a.name,a.line FROM signals a
                      JOIN signals b ON a.name=b.name AND a.path<>b.path
                      JOIN files x ON x.path=a.path JOIN files y ON y.path=b.path
                      WHERE a.name GLOB 'function:*:*' AND a.name NOT GLOB 'function:*:main'
                      AND x.sha<>y.sha""")
    projects = {}

    def group(path):
        if path not in projects:
            projects[path] = experiment(Path(path))
        return projects[path]

    db.executemany("INSERT OR IGNORE INTO edges VALUES(?,?,'reuse','ast',?,?)",
                   ((a, b, line, key.rsplit(":", 1)[1]) for a, b, key, line in rows
                    if group(a) != group(b)))


def index(db, path, text, tree=None):
    if not eligible(path):
        return
    hits = {}
    output = python_signals(tree, hits) if tree is not None else set()
    for n, raw in enumerate(text.splitlines(), 1):
        if n in output or raw.startswith(("FRAME:", "CARRIER:", "CORE_TARGET:", "REPRO:", "MOONSHOT_BRANCH:")):
            continue
        line = raw.lower().replace(" ", "_").replace("-", "_")
        for match in PATTERN.finditer(line):
            hits[match.lastgroup] = min(n, hits.get(match.lastgroup, n))
    db.executemany("INSERT INTO signals VALUES(?,?,?)",
                   ((str(path), name, n) for name, n in hits.items()))


# These rules join unlike vocabularies. Require all signals on each side
# in a single file, and always suggest a falsifiable check.
BRIDGES = (
    ({"orbit", "codebook"}, {"bispectrum", "phase_recovery"},
     "Compare codebook collisions with pair and triple correlations. Test both signs before averaging."),
    ({"autocorrelation", "orbit"}, {"bispectrum", "fourier"},
     "Check which shapes share a power spectrum and whether third moments separate them."),
    ({"fisher", "sensor"}, {"measurement_compression", "phase_loss"},
     "Pool replies by equal likelihood ratios. Compare fault rank and held-out gain against phase loss."),
    ({"identifiability", "sensor"}, {"fisher", "measurement_compression"},
     "Check every identifiable direction before and after pooling, then reprice unseen forecasts."),
    ({"likelihood", "threshold"}, {"neighborhoods", "unanimity"},
     "Check first exclusion at every prefix under the true reply law before releasing a unanimous move."),
    ({"joint", "xor", "shift"}, {"walsh"},
     "Compare XOR correlations by Walsh products against every shift and both marginals."),
    ({"pivot", "divisibility", "binary"}, {"overlap", "svd"},
     "Compare adjacent question spaces before and after XOR alignment. Check every answer."),
    ({"overlap", "svd"}, {"participation", "orthogonal", "overlap"},
     "Predict the participation ratio of summed projectors from principal cosines and check directly."),
    ({"circulant", "shift"}, {"fourier", "convolution"},
     "Try cyclic convolution and verify all boundary shifts against direct evaluation."),
    ({"popcount", "hamming"}, {"syndrome", "gf2"},
     "Compare syndrome classes against the actual flip budget and surviving hypotheses."),
    ({"reversible", "ancilla"}, {"uncompute", "replay"},
     "Replay the inverse with dirty inputs and check borrowed bits and peak live space."),
)


def hints(targets, available):
    """Tiny pointers to worked examples, including from the originating project."""
    targets = tuple(targets)
    for example, origin, label, method, probe in WORKED:
        folder = example.parent
        for path in targets:
            if (probe == "fault" and path.is_relative_to(COMPASS / "studies/geometry/task_equivalence")
                    and available(origin) and available(example)):
                yield ("Research lead | MERA <-> task_equivalence | compare anonymous symbol partitions | "
                       "synthetic control | python3 -B _refactor/connection_checks.py fault")
                break
            source = path == origin or (origin == OVERLAP and path == MERA / origin.name)
            if source or path.is_relative_to(folder):
                if not (available(example) and available(origin)):
                    break
                other = folder if source else origin
                yield (f"Research lead | {label} <-> {folder.name} | {method} | "
                       f"{other.relative_to(LAB)} | python3 -B _refactor/connection_checks.py {probe}")
                break


def scope(db, value):
    path = Path(value)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"Expected a repository or Lab relative path: {value}")
    for base in (path, LAB / path):
        if db.execute("SELECT 1 FROM files WHERE path=? OR instr(path,?)=1 LIMIT 1",
                      (str(base), str(base) + "/")).fetchone():
            return base
    raise ValueError(f"Outside this graph: {value}. Rebuild to include new work.")


def discover(db, seed, current, against=None, kind=None, limit=3, *,
             reviewed=frozenset(), vault_slot=False, importance=None):
    """Diversify leads by project and method. Check both files before reporting."""
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='signals'").fetchone():
        raise ValueError("Rebuild the graph to index cross-project signals")
    source = scope(db, seed)
    other = scope(db, against) if against else None
    files = {}
    projects = {}
    terms = defaultdict(dict)
    postings = defaultdict(set)
    for name, sha, size, tracked in db.execute("SELECT path,sha,bytes,tracked FROM files"):
        path = Path(name)
        if not eligible(path) or (path.suffix == ".md" and size > 32768 and path.parts[0] != "vault"):
            continue
        files[name] = (path, sha, tracked)
        projects[name] = experiment(path)
        if path.suffix in SOURCE and size >= 512:
            terms[name]["file:" + sha] = 1
    for name, term, line in db.execute("SELECT path,name,line FROM signals"):
        if name in files:
            terms[name][term] = line
    seeds = {name for name, (path, _, _) in files.items() if path.is_relative_to(source)}
    remote = {name for name, (path, _, _) in files.items() if other is None or path.is_relative_to(other)}
    if not seeds:
        raise ValueError("No eligible source or notes in this scope")
    # Follow same-name imports across projects (e.g. MERA entry points to
    # shared EIGEN_HOLO implementations). Keep the actual import as evidence.
    via = {}
    direct = seeds.copy()
    selected = remote.copy()
    for src, dst, line in db.execute(
            "SELECT src,dst,line FROM edges WHERE kind='imports' ORDER BY src,line"):
        if (src not in files or dst not in files or files[src][0].name != files[dst][0].name
                or project(files[src][0]) == project(files[dst][0])):
            continue
        if src in direct and dst not in direct:
            via.setdefault(dst, (src, line))
            seeds.add(dst)
        elif src in selected and dst not in selected and dst not in direct:
            via.setdefault(dst, (src, line))
            remote.add(dst)
    for name in remote - seeds:
        for term in terms[name]:
            postings[term].add(name)
    # Prefer discriminating evidence. Never join every pair of files under a
    # common term such as 'shift'. Broad directory queries stay bounded.
    best = {}

    def offer(a, b, category, score, left, right, check):
        if (kind and category != kind) or projects[a] == projects[b]:
            return
        if reviewed and frozenset(((a, files[a][1]), (b, files[b][1]))) in reviewed:
            return
        if category in ("transfer", "related"):
            if files[a][0].suffix == files[b][0].suffix == ".md":
                return
            if (files[b][0].suffix == ".md" or files[a][0].suffix == ".md") and not (
                    a.startswith("vault/") or b.startswith("vault/")):
                score *= 0.25
        example_key = ""
        if category == "transfer":
            for example, origin, label, _, probe in WORKED:
                if {files[a][0], files[b][0]} == {example, origin}:
                    example_key = probe
                    check += f" {label} probe | python3 -B _refactor/connection_checks.py {probe}"
        key = (category, projects[b], example_key)
        sibling = project(files[a][0]) == project(files[b][0])
        # With equally strong evidence prefer the user's higher-rated note.
        priority = importance.get(b, 0) if importance else 0
        candidate = (not example_key, -score, (sibling, -priority), a, b, left, right, check, example_key)
        if key not in best or candidate < best[key]:
            best[key] = candidate

    for a in sorted(seeds):
        signals = terms[a]
        for term in signals:
            if term.startswith("file:"):
                for b in postings[term]:
                    offer(a, b, "copy", len(signals), [term], [term],
                          "Identical SHA-256. Check both consumers and frozen evidence before cleanup.")
            elif term.startswith("function:"):
                for b in postings[term]:
                    if files[a][1] != files[b][1]:
                        matches = sorted(t for t in signals.keys() & terms[b].keys() if t.startswith("function:"))
                        if term != matches[0]:
                            continue
                        offer(a, b, "reuse", len(matches), matches[:3], matches[:3],
                              "Matching Python function AST. Compare globals and replay contracts before sharing.")
        for x, y, check in BRIDGES:
            for left, right in ((x, y), (y, x)):
                if left <= signals.keys():
                    for b in set.intersection(*(postings[t] for t in right)):
                        offer(a, b, "transfer", len(left | right) + len(signals.keys() & terms[b].keys() & TERMS.keys()),
                              sorted(left), sorted(right), check)
        rare = {t for t in signals if ":" not in t and 0 < len(postings[t]) <= 200}
        for b in set().union(*(postings[t] for t in rare)):
            if projects[a] == projects[b]:
                continue
            shared = signals.keys() & terms[b].keys() & TERMS.keys()
            if len(shared) < 2 or (len(shared) == 2 and len(shared & rare) < 2) or files[a][1] == files[b][1]:
                continue
            strongest = sorted(shared, key=lambda t: (len(postings[t]), t))[:4]
            score = sum(1 / len(postings[t]) ** 0.5 for t in strongest)
            offer(a, b, "related", score, strongest, strongest,
                  "Shared methods only. Compare assumptions and test a small counterexample.")
    results, seen, methods = [], set(), set()
    verified = set()

    def evidence(name, keys):
        path, sha, tracked = files[name]
        if path not in verified:
            if not current(path, sha):
                raise ValueError(f"Stale discovery evidence: {path}. Rebuild the graph.")
            verified.add(path)
        info = dict(path=name, tracked=bool(tracked), lines={k: terms[name][k] for k in keys})
        if name in via and keys:
            caller, line = via[name]
            info["via"] = evidence(caller, [])
            info["via"]["lines"]["imports"] = line
        return info

    # First round gives research, architecture and cleanup a chance each.
    queues = {k: sorted(v for (category, _, _), v in best.items() if category == k)
              for k in ("transfer", "copy", "reuse", "related")}
    # Use at most one of the existing results for the best applicable note.
    # Keep explicitly scoped searches (including --against vault) unrestricted.
    notes = []
    if vault_slot and not other and source.parts[0] != "vault":
        for category, queue in queues.items():
            notes.extend((category, row) for row in queue if row[4].startswith("vault/"))
            queues[category] = [row for row in queue if not row[4].startswith("vault/")]
    budget = limit - 1 if notes and limit > 1 else limit
    while any(queues.values()) and len(results) < budget:
        for category, queue in queues.items():
            while queue:
                _, _, _, a, b, left, right, check, probe = queue.pop(0)
                method = (tuple(left), tuple(right))
                if (projects[b] in seen and not probe) or (category in ("transfer", "reuse") and method in methods):
                    continue
                seen.add(projects[b])
                if category in ("transfer", "reuse"):
                    methods.add(method)
                results.append(dict(kind=category, probe=probe or None, source=evidence(a, left),
                                    target=evidence(b, right), check=check))
                break
            if len(results) >= budget:
                break
    if notes and len(results) < limit:
        # Prefer a second method over repeating the same proposed experiment.
        category, (_, _, _, a, b, left, right, check, probe) = next(
            ((k, row) for k, row in notes if (tuple(row[5]), tuple(row[6])) not in methods),
            notes[0])
        results.append(dict(kind=category, probe=probe or None, source=evidence(a, left),
                            target=evidence(b, right), check=check))
    return results


def display(result):
    def point(item):
        def label(key):
            if key.startswith("function:") and key.count(":") == 2:
                return key.rsplit(":", 1)[1]
            return key.split(":")[0]
        lines = ", ".join(f"{label(name)}@{line}" for name, line in item["lines"].items())
        flag = " (vault)" if item["path"].startswith("vault/") else ("" if item["tracked"] else " draft")
        prefix = point(item["via"]) + " -> " if "via" in item else ""
        return f"{prefix}{item['path']}{flag} ({lines})"
    return (f"[{result['kind']}] {point(result['source'])} <-> {point(result['target'])}\n"
            f"  {result['check']}")
