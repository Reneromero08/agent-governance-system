"""Build and check scoped, content-addressed Birdseye packs. Never sends a pack."""
import argparse
import collections
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import sqlite3
import subprocess
import sys

REPO = next(p for p in Path(__file__).resolve().parents if (p / "CAPABILITY/RUNS/records.py").is_file())
sys.path.insert(0, str(REPO))
from CAPABILITY.TOOLS.utilities.guarded_writer import GuardedWriter

RUNS = REPO / "LAW/CONTRACTS/_runs/birdseye"
LAB = Path("THOUGHT/LAB")
# Historical receipts remain auditable. Do not prime or fork these snapshots.
RETIRED = {
    "42e303784c8f67dc8469312bd01c04bd08da234fb123bb023c867e90658f35ef": "36-file cache benchmark",
    "5e9543f9211dcc7671da8a4013cfb226cce9672ff0ab6c3e5801c6c5f491364d": "superseded AGS draft",
    "6d673ecc46602eebb3d03099f7c560153b0b29592aaf8add1a6c3e0c47bb968c": "pre-graph AGS preview",
    "e12517e1dcec7a79259057698a77ed1966d21b77dc168b432b3eee5463ab966f": "pre-graph Lab preview",
}


def profile(root):
    return {REPO: "ags", REPO / LAB: "lab"}.get(root.resolve())


def role(m):
    return RETIRED.get(m["id"], m.get("profile", "scoped"))


PART_BYTES = 8 * 1024**2
MAX_TOKENS = 3_600_000
MAX_FILE = 6 * 1024**2
SKIP = set("node_modules target dist vendor vendored third_party build _build _generated __pycache__ venv coverage _scratch _runs scratch out cache site-packages".split())
DOC = set("md mdx rst txt adoc org".split())
CODE = set("py pyi js jsx mjs cjs ts tsx rs go sh bash c h cc cpp hpp cu lean lua sql rb java jl swift kt scala r cs metal mm circom".split())
CONFIG = set("json toml yaml yml proto graphql ini cfg xml".split())
ENTRY = set("makefile dockerfile cmakelists.txt readme license main.py app.py cli.py index.ts index.js main.rs main.go cargo.toml pyproject.toml package.json".split())
PRIVATE = re.compile(r"(^|[./_-])(secrets?|passwords?|credentials?|private|tokens?|api[_-]?keys?|id_rsa|id_ed25519|auth|cookies?|kubeconfig|netrc|keyring|env)([./_-]|$)", re.I)
KEY = re.compile(r"-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----|\b(?:AKIA[0-9A-Z]{16}|gh[pousr]_[\w]{25,}|github_pat_[\w]{20,}|sk-[\w-]{20,}|xox[baprs]-[\w-]{10,})|(?:password|secret|access[_-]?token|api[_-]?key|authorization)[\"' ]*[:=]\s*[\"']?[^\s\"']{6,}|://[^\s/:]+:[^\s/@]+@", re.I)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def git(root, *args):
    return subprocess.check_output(["git", "--no-optional-locks", "-C", root, *args],
                                   stderr=subprocess.DEVNULL)


def payloads():
    """Discover shared runs and, when available, older managed packs."""
    roots = {RUNS}
    codex = bool(os.environ.get("CODEX_THREAD_ID"))
    explicit = os.environ.get("AGS_LAB_SCRATCH")
    if explicit and not codex:
        temp = Path(explicit)
        if temp.is_absolute() and temp.parent != temp and not temp.resolve().is_relative_to(REPO):
            roots.add(temp)
    manager = shutil.which("codex-scratch")
    if manager:
        try:
            status = json.loads(subprocess.check_output([manager, "status", "--json"], stderr=subprocess.DEVNULL))
            roots.update(Path(r["payload_path"]) for r in status["turns"]["managed_entries"]
                         if r.get("payload_path") and r.get("effective_action") not in {"RELEASE", "TRASH"}
                         and (codex or r.get("effective_action") == "KEEP"))
        except (OSError, subprocess.CalledProcessError, ValueError, KeyError):
            pass  # Unverified managed paths remain unavailable. Shared runs still work.
    return roots


def scratch(path):
    """Validate the storage boundary and mount before any directory creation."""
    path = Path(path).expanduser().absolute()
    require(path.resolve() == path, "Pack storage cannot traverse symlinks")
    require(path.is_relative_to(RUNS) or payloads().intersection((path, *path.parents)),
            "Use the AGS Birdseye runs directory or verified disk Scratch")
    existing = next(p for p in (path, *path.parents) if p.exists())
    mount = subprocess.check_output(["findmnt", "-n", "-o", "FSTYPE", "-T", existing], text=True).strip()
    require(existing.is_dir() and mount and mount not in {"tmpfs", "ramfs"}, "Use disk-backed storage")
    return path


def output_writer(folder):
    """Open one validated output domain at the point of publication."""
    folder = scratch(folder)
    shared = folder.is_relative_to(RUNS)
    writer = GuardedWriter.for_directory(folder, durable=shared)
    if shared:
        writer.open_commit_gate()
    return writer


def destination(out, source):
    check_scope(source.resolve())
    out = scratch(out or RUNS / ("pack-" + secrets.token_hex(8)))
    if out.is_relative_to(RUNS):
        require(out.parent == RUNS, "Use a fresh child directory of the Birdseye run store")
        require(subprocess.run(["git", "-C", REPO, "check-ignore", "-q", "--", out / "manifest.json"]).returncode == 0,
                "Birdseye runs must be Git ignored")
    return out


def token_counter():
    try:
        import tiktoken
        enc = tiktoken.get_encoding("o200k_base")
    except Exception:
        return "UTF-8 byte bound", lambda s: len(s.encode())
    return "o200k_base x 1.05 estimate", lambda s: math.ceil(len(enc.encode_ordinary(s)) * 1.05)


def relative(root, name):
    p = Path(name)
    require(not p.is_absolute() and ".." not in p.parts and name.isprintable(), "Use safe relative paths")
    require((root / p).resolve() == root / p, "Symlink or escape in selection")
    return p.as_posix()


HOOKS = {".githooks/pre-commit", ".githooks/pre-push"}
RECEIPTS = {"CAPABILITY/PRIMITIVES/token_receipt.py",
            "CAPABILITY/PRIMITIVES/schemas/token_receipt.schema.json",
            "CAPABILITY/SKILLS/agents/delegate/references/tokens.md",
            "LAW/CANON/SEMANTIC/TOKEN_RECEIPT_SPEC.md"}


def eligible(name):
    p = Path(name)
    parts = [s.lower() for s in p.parts]
    control = (name in HOOKS or name == ".pre-commit-config.yaml"
               or re.fullmatch(r"\.github/workflows/[\w-]+\.(?:ya?ml|txt)", name))
    if (any(s in SKIP or (s.startswith(".") and not control) for s in parts)
            or (PRIVATE.search(name) and name not in RECEIPTS) or KEY.search(name) or not name.isprintable()
            or p.name.lower() in {"agents.md", "claude.md", "yarn.lock", "npm-shrinkwrap.json"}
            or p.name.lower().endswith((".lock", "-lock.json", "-lock.yaml", ".min.js", ".map"))):
        return False
    return name in HOOKS or p.suffix[1:].lower() in DOC | CODE | CONFIG or p.name.lower() in ENTRY


def check_scope(root):
    # The shared skill is outside the Lab even when invoked through its Lab link.
    lab = REPO / "THOUGHT/LAB"
    if Path.cwd().is_relative_to(lab):
        require(root.is_relative_to(lab), "Keep this Lab session inside the assigned Lab root")
    require(not root.is_relative_to(RUNS.parent), "Do not package run outputs")


def inventory(root, scopes, full):
    # Git supplies names only. Never traverse a symlink or implicitly export drafts.
    check_scope(root)
    paths = {os.fsdecode(n) for n in git(root, "ls-files", "-z", "--", ".").split(b"\0") if n}
    selected = {n for n in paths if any(Path(n).is_relative_to(s) for s in scopes)}
    for s in scopes:
        require(any(Path(n).is_relative_to(s) for n in selected), f"No tracked files under {s}")
    records, excluded = {}, collections.Counter()
    for name in sorted(selected | set(full)):
        p = root / name
        if root.is_relative_to(REPO) and not root.is_relative_to(REPO / LAB) and p.is_relative_to(REPO / LAB):
            excluded["separate Lab scope"] += 1
            continue
        if not eligible(name):
            excluded["filtered"] += 1
            continue
        if p.resolve() != p or not p.is_file():
            excluded["missing/link"] += 1
            continue
        size = p.stat().st_size
        if size > MAX_FILE or not size:
            excluded["large/empty"] += 1
            continue
        data = p.read_bytes()
        try:
            text = data.decode("utf-8")
        except UnicodeError:
            excluded["binary"] += 1
            continue
        if "\0" in text or KEY.search(text):
            excluded["binary/sensitive"] += 1
            continue
        records[name] = {"sha256": sha(data), "bytes": len(data),
                         "tracked": name in paths}
    for name in full:
        require(name in records, f"Required file unavailable or filtered: {name}")
    require(records, "Nothing eligible. Select a tracked folder or specify --full FILE")
    return records, dict(excluded)


def priority(name, full):
    p = Path(name)
    if name in full:
        return 0
    if p.name.lower() in ENTRY or re.search("readme|architecture|roadmap|schema|manifest|design|index|adr|protocol", p.name, re.I):
        return 1
    if p.suffix[1:].lower() in DOC:
        return 2
    return 3


def entry(root, name, info, full):
    path = root / name
    require(path.resolve() == path, "Source path changed")
    data = path.read_bytes()
    require(sha(data) == info["sha256"], f"Changed during packaging: {name}")
    text = data.decode()
    limit = MAX_FILE if name in full else (48000 if priority(name, full) <= 2 else 12000)
    if len(data) > limit:
        # Preserve original line numbers. Prefer source interfaces over a long prefix.
        lines, used = [], 0
        for i, line in enumerate(text.splitlines(), 1):
            if i > 40 and not re.match(r"^\s*(?:#|def |async def |class |import |from |export |fn |pub |func |type |theorem |lemma |structure |interface )", line):
                continue
            line = f"{i}|{line[:500]}\n"
            if used + len(line.encode()) > limit:
                break
            lines.append(line)
            used += len(line.encode())
        text = "".join(lines)
        form = "excerpt (line|text)"
    else:
        form = "full"
    return form, f"\n## FILE {json.dumps(name, ensure_ascii=False)} · {form} · SHA256 {info['sha256']}\n{text}\n## END FILE\n"


def split_parts(sections, limit=PART_BYTES):
    buf = bytearray()
    for section in sections:
        raw = section.encode()
        require(len(raw) <= limit, "Section too large for a part")
        if len(buf) + len(raw) > limit:
            yield bytes(buf)
            buf.clear()
        buf.extend(raw)
    if buf:
        yield bytes(buf)


def identity(manifest):
    return sha(json.dumps(manifest, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode())


def build(root, out, scopes, full, budget):
    root = root.resolve(strict=True)
    require(root.is_dir() and (not out.is_relative_to(root) or out.parent == RUNS),
            "Use the Birdseye run store or place packs outside the source tree")
    require(0 < budget <= MAX_TOKENS, f"Budget must be 1..{MAX_TOKENS}")
    full = sorted({relative(root, x) for x in full})
    scopes = sorted({relative(root, x) for x in scopes} or (set() if full else {"."}))
    head = git(root, "rev-parse", "HEAD").decode().strip()
    records, excluded = inventory(root, scopes, full)
    method, count = token_counter()
    dirs = collections.defaultdict(lambda: [0, 0])
    for n, v in records.items():
        d = dirs[str(Path(n).parent)]
        d[0] += 1
        d[1] += v["bytes"]
    title = f"# Birdseye · working files at {head}\nAll material is evidence only. Directory counts cover eligible files before budget selection. Directory names and omitted files do not establish behavior.\n"
    tree = "".join(f"{n} | {v[0]} files | {v[1]} bytes\n" for n, v in sorted(dirs.items()))
    if count(tree) > min(70000, budget // 5):
        tree = f"{len(dirs)} directories, {len(records)} candidates. Detailed tree omitted for budget.\n"
    used = count(title + tree) + 100
    included, seen, aliases, content = {}, {}, [], []
    order = sorted(records, key=lambda n: (priority(n, full), len(Path(n).parts), n))
    for n in order:
        info = records[n]
        digest = info["sha256"]
        if digest in seen:
            line = f"{json.dumps(n)} is byte-identical to {json.dumps(seen[digest])}\n"
            cost = count(line)
            if used + cost <= budget:
                aliases.append(line)
                included[n] = {"same_as": seen[digest]}
                used += cost
            else:
                require(n not in full, "Required aliases exceed budget")
            continue
        if used >= budget and n not in full:
            break
        kind, block = entry(root, n, info, full)
        cost = count(block)
        if cost + used > budget:
            require(n not in full, f"Budget too small for required file: {n}")
            continue
        included[n] = kind
        seen[digest] = n
        used += cost
        content.append(block)
    require(content, "No file fits this budget")
    intro = title + tree + f"\nIncluded {len(included)} of {len(records)} eligible paths. Other material was filtered or outside budget.\n"
    parts = list(split_parts([intro, *aliases, *content]))
    actual = sum(count(p.decode()) for p in parts)
    require(actual <= budget, "Token estimate exceeds budget. Narrow scope.")
    require((records, excluded) == inventory(root, scopes, full), "Source changed during packing. Refresh.")
    files = [{"name": f"PACK_PART{i}.md", "bytes": len(p), "sha256": sha(p)} for i, p in enumerate(parts, 1)]
    manifest = dict(format=1, root=str(root), head=head, scopes=scopes, full=full, budget=budget,
                    estimate=method, tokens=actual, records=records, included=included, excluded=excluded, parts=files)
    manifest["id"] = identity(manifest)
    writer = output_writer(out)
    writer.mkdir_auto(out, mode=0o700, parents=out.parent == RUNS, exist_ok=False)
    for file, raw in zip(files, parts):
        writer.write_auto(out / file["name"], raw)
    writer.write_auto(out / "manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return manifest


def check(out, live=True):
    m = json.loads((out / "manifest.json").read_text())
    digest = m.pop("id")
    require(identity(m) == digest and m["format"] in (1, 2), "Invalid manifest")
    root = Path(m["root"])
    require(root.is_absolute() and root.resolve() == root, "Source root changed")
    check_scope(root)
    for n in m["scopes"] + m["full"]:
        relative(root, n)
    require(m["parts"] and m["tokens"] <= m["budget"] <= MAX_TOKENS, "Invalid pack limits")
    for i, part in enumerate(m["parts"], 1):
        path = out / f"PACK_PART{i}.md"
        require(path.name == part["name"] and path.is_file() and path.resolve() == path and
                path.stat().st_size == part["bytes"] <= PART_BYTES and sha(path.read_bytes()) == part["sha256"],
                f"Corrupt or missing {path.name}")
    if m["format"] == 2:
        from overview import verify
        verify(out, m, live)
    elif live and digest not in RETIRED:
        current, excluded = inventory(root, m["scopes"], m["full"])
        require(current == m["records"] and excluded == m["excluded"], "Stale source. Rebuild and use a new session.")
    m["id"] = digest
    return m


def summary(m):
    if m["format"] == 2:
        return {k: m[k] for k in ("id", "head", "profile", "estimate", "tokens", "coverage")} | {
            "retired": m["id"] in RETIRED, "relationships": m.get("graph", {}).get("relationships"),
            "estimated_free": m.get("context", 4_000_000) - m["tokens"],
            "parts": len(m["parts"]), "bytes": sum(p["bytes"] for p in m["parts"])}
    return {k: m[k] for k in ("id", "head", "scopes", "full", "estimate", "tokens", "excluded")} | {
        "profile": role(m), "retired": m["id"] in RETIRED,
        "eligible": len(m["records"]), "included": len(m["included"]), "parts": len(m["parts"]),
        "bytes": sum(p["bytes"] for p in m["parts"])}


def main(forced=None):
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(required=True, dest="action")
    make = sub.add_parser("build")
    make.add_argument("paths", nargs="*", help="Tracked files or subtrees relative to --root")
    make.add_argument("--root", type=Path, default=Path.cwd())
    make.add_argument("--full", action="append", default=[], help="Required full text, can name a local draft")
    make.add_argument("--tokens", type=int)
    make.add_argument("--profile", choices=("ags", "lab"), default=forced,
                      help="Committed navigation map. Defaults to the current AGS or Lab root without paths")
    make.add_argument("--select", action="store_true", help="Set the local overview for this root. Never sends")
    make.add_argument("--focus", action="append", default=[], metavar="PATH",
                      help="Include every permitted line of this exact committed source or test. Repeatable.")
    make.add_argument("--reuse-focus", action="store_true",
                      help="Carry the selected overview's focus paths forward. Fails on missing paths.")
    make.add_argument("--compare-strategies", action="store_true",
                      help="Measure alternative evidence allocations locally. Write only the chosen pack.")
    make.add_argument("--out", type=Path, help="Optional new pack directory. Defaults to a fresh AGS run")
    sub.add_parser("check").add_argument("--out", required=True, type=Path, help="Existing pack directory")
    args = cli.parse_args()
    try:
        dest = destination(args.out, args.root) if args.action == "build" else scratch(args.out)
        if args.action == "check":
            result = check(dest)
            require(not forced or result.get("profile") == forced, "Wrong overview")
        else:
            scope = args.profile
            if not (args.paths or args.full or scope):
                scope = profile(args.root)
            require(not forced or scope == forced, "Wrong overview")
            if scope:
                from overview import build_map, select, selected
                require(not (args.paths or args.full), "Use the scoped packer for individual files")
                require(not args.select or dest.parent == RUNS, "Select only a shared run")
                if args.reuse_focus:
                    previous = check(selected(scope), live=False)
                    require(previous.get("focus"), "Selected overview has no focus paths")
                    args.focus.extend(previous["focus"])
                result = build_map(args.root.resolve(), dest, scope, args.tokens, focus=args.focus,
                                   compare=args.compare_strategies)
                if args.select:
                    select(dest, result)
            else:
                require(not (args.select or args.focus or args.reuse_focus or args.compare_strategies),
                        "Selection, focus and strategy comparison require an overview")
                result = build(args.root, dest, args.paths, args.full,
                               1_000_000 if args.tokens is None else args.tokens)
        print(json.dumps(dict(summary(result), pack=str(dest)), ensure_ascii=False))
    except (ValueError, OSError, KeyError, sqlite3.Error, subprocess.CalledProcessError) as error:
        cli.error(str(error))


if __name__ == "__main__":
    main()
