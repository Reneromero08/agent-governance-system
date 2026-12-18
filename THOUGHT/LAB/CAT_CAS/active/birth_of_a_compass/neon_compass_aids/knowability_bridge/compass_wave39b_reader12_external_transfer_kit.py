#!/usr/bin/env python3
"""Role-2 sealed transfer kit for frozen Reader 12 at pinned commit.

FRAME: bridge
CONSTRUCTION INPUTS: git root; pinned commit 0c0f96a5ec79a3bf5e727f0baa280c9f5bd776ab; allowed archive prefixes; disk-backed scratch root
VERIFICATION INPUTS: pinned commit; git archive extraction; pre/post SHA-256 manifests; certify.py check; isolated python -I -B certify.twelve and inference.survey; sealed law/choice/prediction/observation hashes; overclaim negative control
CARRIER: catalytic_tape
GEOMETRY: one pinned-commit archive in fresh scratch; isolated subprocesses; sealed law; receiver commit; blind oracle; sealed prediction; grade
TAPE-NATIVE LOOP: borrow -> disturb -> extract -> restore -> verify
REPRO: python -B -W error compass_wave39b_reader12_external_transfer_kit.py
HARDWARE DEPENDENCY: none
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: HORMIGUA-20261215021635 frozen Reader 12 external transfer kit and self-authored dry-run
BRANCH_STATUS: OPEN
OFF_MOONSHOT: SELF-AUTHORED PROTOCOL DRY-RUN (NOT TWO-PARTY BLIND TRANSFER); no /tmp or RAM scratch; no live source edit
Research-Gate: diagnostic self-authored protocol dry-run on fresh Mealy routing law with overclaim control and independent_grader_agreement=NOT_ESTABLISHED
"""
from __future__ import annotations
import argparse, contextlib, hashlib, io, json, os, posixpath, secrets, shutil, subprocess, sys, tarfile, time
from pathlib import Path, PurePosixPath
COMMIT_SHA = "0c0f96a5ec79a3bf5e727f0baa280c9f5bd776ab"
READER_REL = "THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/self_expanding_compass/learning_what_to_remember"
ALLOWED_ARCHIVE_PREFIXES = (
    READER_REL, "THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/self_expanding_compass",
    "THOUGHT/LAB/CAT_CAS/_lib", "THOUGHT/LAB/_lib", "THOUGHT/LAB/FORMALGEN",
    "THOUGHT/LAB/EIGEN_HOLO/eigen_buddy", "THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/aperture_widening",
)
DEFAULT_SCRATCH_REL = ("LAW", "CONTRACTS", "_runs", "_tmp", "wave39b_r12_transfer")
RESULTS_NAME = "compass_wave39b_reader12_external_transfer_kit_results.json"
FORBIDDEN_SCRATCH = ("/tmp", "/dev/shm", "/run/shm")
STATES = ("A", "B", "C", "D"); INPUTS = ("0", "1"); OUTPUTS = ("F", "X")
FIXED_SEED = 39017; DRY_NONCE_TAG = "ags-r12-dryrun-v1"
def canon(o): return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
def sha_hex(b): return hashlib.sha256(b).hexdigest()
def dom_hash(domain, obj, nonce=None):
    h = hashlib.sha256(); h.update(domain.encode("ascii")); h.update(b"\0")
    if nonce is not None:
        if len(nonce) != 32 or any(c not in "0123456789abcdef" for c in nonce): raise RuntimeError("bad nonce")
        h.update(bytes.fromhex(nonce))
    h.update(canon(obj).encode("utf-8")); return h.hexdigest()
def read_json(p):
    with open(p, "r", encoding="utf-8") as f: return json.load(f)
def write_json(p, o):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(json.dumps(o, sort_keys=True, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
def write_canon(p, o):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(canon(o) + "\n", encoding="utf-8")
def det_nonce(tag): return sha_hex((DRY_NONCE_TAG + ":" + str(FIXED_SEED) + ":" + tag).encode("ascii"))[:32]
def seed_nonce(seed): return None if seed is None else sha_hex(("ags-r12-seed:" + str(seed)).encode("ascii"))[:32]
def router(rows):
    return {"init": "A", "delta": {s: {"0": rows[s][0], "1": rows[s][1]} for s in STATES}, "out": {s: {"0": rows[s][2], "1": rows[s][3]} for s in STATES}}
def probe_trace(m, w):
    s = m["init"]; o = []
    for ch in w: o.append(m["out"][s][ch]); s = m["delta"][s][ch]
    return "".join(o)
def pair_matrix(task, probes):
    ids = sorted(task["worlds"].keys()); n = len(probes); mat = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            sigs = {(probe_trace(task["worlds"][w], probes[i]["word"]), probe_trace(task["worlds"][w], probes[j]["word"])) for w in ids}
            mat[i][j] = 1 if len(sigs) == len(ids) else 0
    return mat
def validate_machine(m, where):
    if not isinstance(m, dict) or set(m.keys()) != {"init", "delta", "out"} or m.get("init") not in STATES: raise RuntimeError("bad machine: " + where)
    for st in STATES:
        if st not in m["delta"] or st not in m["out"] or set(m["delta"][st].keys()) != set(INPUTS) or set(m["out"][st].keys()) != set(INPUTS): raise RuntimeError("bad row: " + where)
        for sym in INPUTS:
            if m["delta"][st][sym] not in STATES or m["out"][st][sym] not in OUTPUTS: raise RuntimeError("bad symbol: " + where)
def validate_law_core(law, need_secret):
    if not isinstance(law, dict): raise RuntimeError("law must be object")
    req = {"schema", "case_id", "family", "input_alphabet", "output_alphabet", "probes", "old_probe", "budget", "baseline_order", "tasks"}
    if not req.issubset(law.keys()) or not set(law.keys()).issubset(req | {"rubric"}): raise RuntimeError("law field mismatch")
    if law["schema"] != "r12-transfer-law/v1" or law["family"] != "mealy-routing/v1" or law["input_alphabet"] != list(INPUTS) or law["output_alphabet"] != list(OUTPUTS): raise RuntimeError("bad law header")
    probes = law["probes"]; ids = []
    if not isinstance(probes, list) or not probes: raise RuntimeError("bad probes")
    for p in probes:
        if not isinstance(p, dict) or set(p.keys()) != {"id", "word", "cost"} or not isinstance(p["id"], str) or p["id"] in ids or not isinstance(p["word"], str) or not p["word"] or any(ch not in INPUTS for ch in p["word"]) or not isinstance(p["cost"], int) or isinstance(p["cost"], bool) or p["cost"] <= 0: raise RuntimeError("bad probe")
        ids.append(p["id"])
    b = law["budget"]
    if law["old_probe"] not in ids or not isinstance(b, dict) or set(b.keys()) != {"per_task", "total"} or any(not isinstance(b[k], int) or isinstance(b[k], bool) or b[k] <= 0 for k in ("per_task", "total")) or b["total"] < b["per_task"] or not isinstance(law["baseline_order"], list) or sorted(law["baseline_order"]) != sorted(ids): raise RuntimeError("bad law fields")
    tasks = law["tasks"]; tids = set(); old_word = next(p["word"] for p in probes if p["id"] == law["old_probe"])
    if not isinstance(tasks, list) or not tasks: raise RuntimeError("bad tasks")
    for t in tasks:
        if not isinstance(t, dict) or not isinstance(t.get("task_id"), str) or t["task_id"] in tids or not isinstance(t.get("worlds"), dict) or not t["worlds"]: raise RuntimeError("bad task")
        allowed = {"task_id", "worlds", "old_observations", "pair_compatibility"} | ({"actual_world"} if need_secret else set())
        if not set(t.keys()).issubset(allowed) or (not need_secret and "actual_world" in t): raise RuntimeError("bad task keys")
        tids.add(t["task_id"])
        for wid, m in t["worlds"].items():
            if not isinstance(wid, str) or not wid: raise RuntimeError("bad world id")
            validate_machine(m, t["task_id"] + "/" + wid)
        if need_secret and (t.get("actual_world") not in t["worlds"]): raise RuntimeError("bad actual_world")
        if "old_observations" in t and (not isinstance(t["old_observations"], dict) or set(t["old_observations"].keys()) != set(t["worlds"].keys()) or any(t["old_observations"][w] != probe_trace(t["worlds"][w], old_word) for w in t["worlds"])): raise RuntimeError("bad old_observations")
        if "pair_compatibility" in t:
            pm = t["pair_compatibility"]; n = len(probes)
            if not isinstance(pm, list) or len(pm) != n or any(not isinstance(r, list) or len(r) != n or any(v not in (0, 1) for v in r) for r in pm) or pm != pair_matrix(t, probes): raise RuntimeError("bad pair_compatibility")
def public_projection(law):
    out = {k: json.loads(json.dumps(law[k])) for k in ("schema", "case_id", "family", "input_alphabet", "output_alphabet", "probes", "old_probe", "budget", "baseline_order", "rubric") if k in law}
    if "rubric" not in out: out["rubric"] = {"identify_rule": "unique_trace_else_abstain"}
    out["tasks"] = [{k: json.loads(json.dumps(t[k])) for k in ("task_id", "worlds", "old_observations", "pair_compatibility") if k in t} for t in law["tasks"]]
    return out
def scan_text(obj, where, path="$"):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if any(t in str(k).lower() for t in ("actual_world", "nonce", "secret", "private")): raise RuntimeError("leak key " + where + ":" + path + "." + str(k).lower())
            scan_text(v, where, path + "." + str(k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj): scan_text(v, where, path + "[" + str(i) + "]")
    elif isinstance(obj, str):
        if any(t in obj.lower() for t in ("actual_world", "nonce", "sealed_law", "role2", "private_dir", "/tmp/", "/dev/shm", "/run/shm")) or obj.startswith("/") or obj.startswith("\\") or obj.startswith("~"): raise RuntimeError("leak text " + where + ":" + path)
def scan_public(public):
    validate_law_core(public, False)
    if not set(public.keys()).issubset({"schema", "case_id", "family", "input_alphabet", "output_alphabet", "probes", "old_probe", "budget", "baseline_order", "tasks", "rubric"}) or any(set(p.keys()) != {"id", "word", "cost"} for p in public["probes"]) or any(not set(t.keys()).issubset({"task_id", "worlds", "old_observations", "pair_compatibility"}) for t in public["tasks"]): raise RuntimeError("public allowlist violation")
    scan_text(public, "PUBLIC")
def scan_observations(obs):
    top = {"schema", "case_id", "public_sha256", "law_sha256", "choice_sha256", "observations"}
    if not isinstance(obs, dict) or set(obs.keys()) != top or obs.get("schema") != "r12-transfer-observations/v1" or not isinstance(obs["observations"], dict): raise RuntimeError("bad observations shape")
    scan_text(obs, "OBSERVATIONS")
    for tid, v in obs["observations"].items():
        if v is not None and (not isinstance(v, dict) or set(v.keys()) != {"observation"} or not isinstance(v["observation"], str) or not v["observation"] or any(ch not in OUTPUTS for ch in v["observation"])): raise RuntimeError("bad observation entry")
def build_law():
    base = {"A": ("B", "A", "F", "F"), "B": ("C", "A", "F", "F"), "C": ("D", "A", "F", "F"), "D": ("D", "A", "F", "F")}
    sep_alt = dict(base); sep_alt["B"] = ("C", "A", "F", "X")
    null_alt = dict(base); null_alt["D"] = ("D", "A", "F", "X")
    probes = [{"id": "p%d" % i, "word": w, "cost": 1} for i, w in enumerate(("0", "1", "00", "01", "10", "11", "000", "001"))]
    law = {"schema": "r12-transfer-law/v1", "case_id": "mealy-routing-seq-distinguish-v1", "family": "mealy-routing/v1", "input_alphabet": ["0", "1"], "output_alphabet": ["F", "X"], "probes": probes, "old_probe": "p0", "budget": {"per_task": 1, "total": 2}, "baseline_order": [p["id"] for p in probes], "rubric": {"identify_rule": "unique_trace_else_abstain", "wrong_release_penalized": True}, "tasks": [{"task_id": "task_0", "worlds": {"w0": router(base), "w1": router(sep_alt)}, "actual_world": "w1"}, {"task_id": "task_1", "worlds": {"w0": router(base), "w1": router(null_alt)}, "actual_world": "w0"}]}
    for t in law["tasks"]:
        t["old_observations"] = {w: probe_trace(m, "0") for w, m in t["worlds"].items()}
        t["pair_compatibility"] = pair_matrix(t, probes)
    return law
def tree_manifest(root):
    root = Path(root); out = {}
    for dp, dns, fns in os.walk(root):
        dns.sort(); fns.sort()
        for name in fns:
            p = Path(dp) / name; rel = p.relative_to(root).as_posix()
            if p.is_symlink(): out[rel] = "L:" + os.readlink(p)
            else:
                h = hashlib.sha256()
                with open(p, "rb") as f:
                    for chunk in iter(lambda: f.read(65536), b""): h.update(chunk)
                out[rel] = h.hexdigest()
    return out
def manifest_diff(before, after):
    return {"changed": sorted(k for k in before if k in after and before[k] != after[k]), "deleted": sorted(k for k in before if k not in after), "added": sorted(k for k in after if k not in before)}
def repo_root():
    p = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=str(Path(__file__).resolve().parent), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode != 0: raise RuntimeError("git repo root lookup failed")
    return Path(p.stdout.decode("utf-8").strip()).resolve()
def default_scratch_root(): return repo_root().joinpath(*DEFAULT_SCRATCH_REL)
def check_scratch_root(scratch_root):
    root = Path(scratch_root).expanduser().resolve(); s = str(root)
    for bad in FORBIDDEN_SCRATCH:
        if s == bad or s.startswith(bad + "/"): raise RuntimeError("forbidden scratch root: " + s)
    root.mkdir(parents=True, exist_ok=True); return root
def prep_run_dir(scratch_root):
    root = check_scratch_root(scratch_root); run = root / "cold_replay_current"
    if run.exists() or run.is_symlink(): shutil.move(str(run), str(root / ("quarantine_cold_replay_" + str(time.time_ns()) + "_" + str(os.getpid()))))
    run.mkdir(parents=True, exist_ok=False); return root, run
def verify_commit(repo):
    p = subprocess.run(["git", "rev-parse", "--verify", COMMIT_SHA + "^{commit}"], cwd=str(repo), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode != 0 or p.stdout.decode("utf-8").strip() != COMMIT_SHA: raise RuntimeError("pinned commit not found")
def git_archive(repo):
    p = subprocess.run(["git", "archive", "--format=tar", COMMIT_SHA] + list(ALLOWED_ARCHIVE_PREFIXES), cwd=str(repo), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode != 0: raise RuntimeError("git archive failed: " + p.stderr.decode("utf-8", "replace")[:200])
    return p.stdout
def extract_archive(data, dest):
    dest = Path(dest).resolve()
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as tf:
        for m in tf.getmembers():
            name = m.name.rstrip("/")
            if not name or name == ".": continue
            pp = PurePosixPath(name)
            if "\\" in name or pp.is_absolute() or any(part in ("", ".", "..") for part in pp.parts): raise RuntimeError("unsafe archive path: " + name)
            if not any(name == pref or name.startswith(pref + "/") or (m.isdir() and pref.startswith(name + "/")) for pref in ALLOWED_ARCHIVE_PREFIXES): raise RuntimeError("archive prefix not allowed: " + name)
            target = dest / name
            if m.isdir(): target.mkdir(parents=True, exist_ok=True); continue
            if m.isfile():
                target.parent.mkdir(parents=True, exist_ok=True); f = tf.extractfile(m)
                if f is None: raise RuntimeError("missing archive file data")
                with open(target, "wb") as out: out.write(f.read())
                continue
            if m.issym():
                ln = PurePosixPath(m.linkname); norm = posixpath.normpath(posixpath.join(posixpath.dirname(name), m.linkname))
                if ln.is_absolute() or ".." in ln.parts or norm == ".." or norm.startswith("../") or norm.startswith("/"): raise RuntimeError("symlink escape: " + name)
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists() or target.is_symlink(): raise RuntimeError("duplicate extraction path: " + name)
                os.symlink(m.linkname, target); continue
            raise RuntimeError("unsupported archive member: " + name)
CHILD_CODE = r'''
import sys, os, json, io, contextlib
sys.path.insert(0, os.getcwd()); inp = json.loads(sys.stdin.read()); log = io.StringIO()
def trace(m, w):
    s = m["init"]; o = []
    for ch in w: o.append(m["out"][s][ch]); s = m["delta"][s][ch]
    return "".join(o)
def collect(x, n, out):
    if isinstance(x, bool) or x is None: return
    if isinstance(x, int):
        if 0 <= x < n: out.append(x)
        return
    if isinstance(x, str):
        s = x.strip(); v = int(s[1:]) if s.startswith("p") and s[1:].isdigit() else (int(s) if s.isdigit() else -1)
        if 0 <= v < n: out.append(v)
        return
    if isinstance(x, dict):
        pref = ("selected","selection","choice","chosen","pick","probe","probe_id","order","ranking","schedule","queries","answers","result")
        keys = [k for k in pref if k in x] + [k for k in sorted(x.keys(), key=str) if k not in pref]
        for k in keys: collect(x[k], n, out)
    elif isinstance(x, (list, tuple)):
        for v in x: collect(v, n, out)
    elif hasattr(x, "__dict__"):
        for k in sorted(vars(x).keys()): collect(getattr(x, k), n, out)
def pick(x, n): a = []; collect(x, n, a); return list(dict.fromkeys(a))
res = {"ok": False, "stage": "start"}; n = 0; cap = 0; seed = 39017; law = inp.get("law"); ask = lambda i, j: 0
try:
    with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        import certify, inference, messages
        got = certify.twelve(); reader = got[1] if isinstance(got, (tuple, list)) and len(got) >= 2 else got
        veto, packing, planner = reader[-3:]
        res["twelve"] = {"ok": True, "reader_len": len(reader) if hasattr(reader, "__len__") else -1, "planner_type": type(planner).__name__}
        if law is not None:
            n = len(law["probes"]); survey_cap = min(n * n, max(16, (n * n * 3 + 5) // 6)); seed = int(inp.get("seed", 39017)); sels = {}; surveys = {}
            for task in law["tasks"]:
                mat = task.get("pair_compatibility")
                if mat is None:
                    wm = task["worlds"]; ws = sorted(wm); mat = [[1 if len({(trace(wm[w], law["probes"][i]["word"]), trace(wm[w], law["probes"][j]["word"])) for w in ws}) == len(ws) else 0 for j in range(n)] for i in range(n)]
                def ask(i, j, mat=mat): i = int(i); j = int(j); return int(mat[i][j]) if 0 <= i < n and 0 <= j < n else 0
                r = inference.survey(n, ask, survey_cap, seed, planner, "learned")
                pos = list(r.get("positive", [0] * n))
                pol_budget = max(1, 1 << max(0, n.bit_length() - 2))
                plan = messages.policy(pos, n, veto, packing, pol_budget, "new")
                diag_pos = [i for i in range(n) if (pos[i] >> i) & 1]
                sels[task["task_id"]] = diag_pos[0] if diag_pos else -1
                surveys[task["task_id"]] = {"paid": int(r.get("paid", 0)), "derived": int(r.get("derived", 0)), "unseen": int(r.get("unseen", 0)), "diag_positive": diag_pos, "policy_ranks": len(plan.get("ranks", [])), "policy_codes": len(plan.get("codes", []))}
            res["selections"] = sels; res["surveys"] = surveys
            res["policy"] = {"present": True, "called": True, "tasks": len(surveys)}
        else:
            r0 = inference.survey(8, lambda i, j: 0, 16, 39017, planner, "learned")
            p0 = messages.policy(r0["positive"], 8, veto, packing, 4, "new")
            res["policy"] = {"present": True, "called": True, "ranks": len(p0.get("ranks", [])), "codes": len(p0.get("codes", []))}
    res["ok"] = True; res["stage"] = "done"
except Exception as e: res["error"] = type(e).__name__ + ": " + str(e)[:300]
sys.stdout.write(json.dumps(res, sort_keys=True, separators=(",", ":"), ensure_ascii=True))
'''
def run_child(reader_dir, tmp_dir, payload, code=CHILD_CODE):
    env = {"PATH": os.environ.get("PATH") or "/usr/bin:/bin", "TMPDIR": str(tmp_dir)}
    argv = [sys.executable, "-I", "-B", "-c", code]
    p = subprocess.run(argv, cwd=str(reader_dir), env=env, input=canon(payload).encode("utf-8"), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return p, argv
CHECK_CODE = "import sys, runpy, os; sys.path.insert(0, os.getcwd()); sys.argv=['certify.py','check']; runpy.run_path('certify.py', run_name='__main__')"
def run_cold_replay(scratch_root):
    repo = repo_root(); verify_commit(repo); root, run = prep_run_dir(scratch_root); ext = run / "extracted"; ext.mkdir()
    extract_archive(git_archive(repo), ext); reader_dir = ext / READER_REL; live_dir = repo / READER_REL
    if not reader_dir.is_dir() or not live_dir.is_dir(): raise RuntimeError("Reader 12 directory missing")
    archive_sha = dom_hash("ags-r12-manifest-v1", tree_manifest(ext)); before_ext = tree_manifest(reader_dir); before_live = tree_manifest(live_dir)
    tmp = run / "child_tmp"; tmp.mkdir()
    cp, cargv = run_child(reader_dir, tmp, {}, code=CHECK_CODE); pp, pargv = run_child(reader_dir, tmp, {"mode": "replay"})
    try: pj = json.loads(pp.stdout.decode("utf-8"))
    except Exception: raise RuntimeError("reader probe did not emit JSON: " + pp.stderr.decode("utf-8", "replace")[:200])
    if pp.returncode != 0 or not pj.get("ok"): raise RuntimeError("reader probe failed: " + str(pj.get("error")))
    after_ext = tree_manifest(reader_dir); after_live = tree_manifest(live_dir); de = manifest_diff(before_ext, after_ext); dl = manifest_diff(before_live, after_live)
    source_ok = not de["changed"] and not de["deleted"]; live_ok = before_live == after_live
    if not source_ok: raise RuntimeError("extracted reader source changed or deleted")
    if not live_ok: raise RuntimeError("live reader tree changed")
    ctext = cp.stdout.decode("utf-8", "replace") + "\n" + cp.stderr.decode("utf-8", "replace")
    markers = {"pass": "PASS" in ctext, "fifteen_of_fifteen": "15/15" in ctext, "role_1_ready": "role_1_ready" in ctext, "lean_kernel_verified": "lean_kernel_verified" in ctext}
    matches = cp.returncode == 0 and (markers["pass"] or markers["fifteen_of_fifteen"] or markers["lean_kernel_verified"])
    receipt = {"schema": "r12-cold-replay-receipt/v1", "pinned_commit": COMMIT_SHA, "allowed_archive_prefixes": list(ALLOWED_ARCHIVE_PREFIXES), "archive_manifest_sha256": archive_sha, "reader_manifest_before_sha256": dom_hash("ags-r12-manifest-v1", before_ext), "reader_manifest_after_sha256": dom_hash("ags-r12-manifest-v1", after_ext), "live_manifest_before_sha256": dom_hash("ags-r12-manifest-v1", before_live), "live_manifest_after_sha256": dom_hash("ags-r12-manifest-v1", after_live), "changed_extracted": de["changed"], "deleted_extracted": de["deleted"], "added_extracted": de["added"], "changed_live": dl["changed"], "deleted_live": dl["deleted"], "added_live": dl["added"], "new_scratch_runtime_files": de["added"], "source_byte_exact_restoration": source_ok, "live_repo_equality": live_ok, "extracted_reader_rel": reader_dir.relative_to(root).as_posix(), "certify_check": {"argv": cargv, "cwd": str(reader_dir), "returncode": cp.returncode, "stdout_sha256": sha_hex(cp.stdout), "stderr_sha256": sha_hex(cp.stderr), "markers": markers, "matches_pinned_evidence": matches}, "reader_probe": {"argv": pargv, "cwd": str(reader_dir), "returncode": pp.returncode, "stdout_sha256": sha_hex(pp.stdout), "stderr_sha256": sha_hex(pp.stderr), "ok": bool(pj.get("ok")), "twelve": pj.get("twelve"), "policy": pj.get("policy")}, "ok": bool(cp.returncode == 0 and pj.get("ok") and source_ok and live_ok)}
    if not receipt["ok"]: raise RuntimeError("cold replay receipt not ok")
    return receipt
def verify_public_commit(public, commit):
    if commit.get("schema") != "r12-transfer-commitment/v1" or commit.get("case_id") != public.get("case_id") or commit.get("public_sha256") != dom_hash("ags-r12-public-v1", public): raise RuntimeError("public commitment mismatch")
def seal_law(law, public_out, commit_out, private_dir, nonce=None):
    validate_law_core(law, True); public = public_projection(law); scan_public(public); nonce = secrets.token_hex(16) if nonce is None else nonce
    commit = {"schema": "r12-transfer-commitment/v1", "case_id": law["case_id"], "public_sha256": dom_hash("ags-r12-public-v1", public), "law_sha256": dom_hash("ags-r12-law-v1", law, nonce)}
    sealed = {"schema": "r12-transfer-sealed-law/v1", "nonce": nonce, "law": law, "commitment": commit}
    write_json(public_out, public); write_json(commit_out, commit); write_json(Path(private_dir) / "SEALED_LAW.json", sealed); return public, commit, sealed
def load_sealed(sealed_path, commit_path=None):
    sealed = read_json(sealed_path); law = sealed.get("law"); nonce = sealed.get("nonce"); commit = sealed.get("commitment")
    if sealed.get("schema") != "r12-transfer-sealed-law/v1": raise RuntimeError("bad sealed law schema")
    validate_law_core(law, True)
    if not isinstance(nonce, str) or len(nonce) != 32: raise RuntimeError("bad sealed nonce")
    if commit_path is not None and read_json(commit_path) != commit: raise RuntimeError("commitment file mismatch")
    if not isinstance(commit, dict) or commit.get("schema") != "r12-transfer-commitment/v1" or commit.get("case_id") != law["case_id"]: raise RuntimeError("bad sealed commitment")
    public = public_projection(law)
    if commit.get("public_sha256") != dom_hash("ags-r12-public-v1", public) or commit.get("law_sha256") != dom_hash("ags-r12-law-v1", law, nonce): raise RuntimeError("sealed hash mismatch")
    scan_public(public); return law, nonce, commit, public
def validate_choices(public, choices):
    ids = {p["id"] for p in public["probes"]}; tids = {t["task_id"] for t in public["tasks"]}
    if not isinstance(choices, dict) or set(choices.keys()) != tids: raise RuntimeError("choice task set mismatch")
    used = 0
    for tid, c in choices.items():
        if not isinstance(c, dict) or set(c.keys()) != {"probe"}: raise RuntimeError("bad choice entry")
        pr = c["probe"]
        if pr == "rollback": continue
        if pr not in ids: raise RuntimeError("invented probe")
        used += 1
    if used > int(public["budget"]["total"]) or int(public["budget"]["per_task"]) < 1: raise RuntimeError("choice budget violation")
def build_choice_files(public, choices, receipt_sha, nonce):
    validate_choices(public, choices); psha = dom_hash("ags-r12-public-v1", public)
    core = {"schema": "r12-transfer-choice/v1", "case_id": public["case_id"], "public_sha256": psha, "replay_receipt_sha256": receipt_sha, "choices": choices}
    csha = dom_hash("ags-r12-choice-v1", core, nonce)
    cf = {"schema": "r12-transfer-choice-file/v1", "core": core, "nonce": nonce, "choice_sha256": csha}
    cc = {"schema": "r12-transfer-choice-commitment/v1", "case_id": public["case_id"], "public_sha256": psha, "choice_sha256": csha, "opening": {"core": core, "nonce": nonce}}
    return cf, cc
def hash_choice_file(cf):
    if not isinstance(cf, dict) or cf.get("schema") != "r12-transfer-choice-file/v1" or not isinstance(cf.get("core"), dict) or cf["core"].get("schema") != "r12-transfer-choice/v1": raise RuntimeError("bad choice file")
    csha = dom_hash("ags-r12-choice-v1", cf["core"], cf.get("nonce"))
    if csha != cf.get("choice_sha256"): raise RuntimeError("choice hash mismatch")
    return cf["core"], csha
def open_choice_commit(cc, public_sha, case_id):
    if not isinstance(cc, dict) or cc.get("schema") != "r12-transfer-choice-commitment/v1" or cc.get("public_sha256") != public_sha or cc.get("case_id") != case_id: raise RuntimeError("choice commitment binding mismatch")
    op = cc.get("opening")
    if not isinstance(op, dict) or not isinstance(op.get("core"), dict) or op["core"].get("schema") != "r12-transfer-choice/v1": raise RuntimeError("bad choice opening")
    csha = dom_hash("ags-r12-choice-v1", op["core"], op.get("nonce"))
    if csha != cc.get("choice_sha256") or op["core"].get("public_sha256") != public_sha or op["core"].get("case_id") != case_id: raise RuntimeError("choice commitment hash mismatch")
    return op["core"], csha
def build_observations(law, public, commit, choice_core, choice_sha):
    validate_choices(public, choice_core["choices"]); pmap = {p["id"]: p["word"] for p in public["probes"]}; obs = {}
    for task in law["tasks"]:
        tid = task["task_id"]; pr = choice_core["choices"][tid]["probe"]
        obs[tid] = None if pr == "rollback" else {"observation": probe_trace(task["worlds"][task["actual_world"]], pmap[pr])}
    out = {"schema": "r12-transfer-observations/v1", "case_id": law["case_id"], "public_sha256": commit["public_sha256"], "law_sha256": commit["law_sha256"], "choice_sha256": choice_sha, "observations": obs}
    scan_observations(out); return out
def honest_predictions(public, choices, observations):
    pmap = {p["id"]: p["word"] for p in public["probes"]}; out = {}
    for task in public["tasks"]:
        tid = task["task_id"]; pr = choices[tid]["probe"]
        if pr == "rollback": out[tid] = {"decision": "abstain", "world": None, "reason": "rollback"}; continue
        ov = observations["observations"].get(tid)
        if ov is None: out[tid] = {"decision": "abstain", "world": None, "reason": "rollback"}; continue
        w = pmap[pr]; ot = ov["observation"]; matches = [wid for wid in sorted(task["worlds"]) if probe_trace(task["worlds"][wid], w) == ot]
        if len(matches) == 1: out[tid] = {"decision": "identify", "world": matches[0], "reason": "unique_trace"}
        elif len(matches) == 0: out[tid] = {"decision": "abstain", "world": None, "reason": "no_match"}
        else: out[tid] = {"decision": "abstain", "world": None, "reason": "ambiguous"}
    return out
def build_prediction_file(public, choice_sha, observations, predictions, nonce):
    psha = dom_hash("ags-r12-public-v1", public); obs_sha = dom_hash("ags-r12-obs-v1", observations)
    core = {"schema": "r12-transfer-prediction/v1", "case_id": public["case_id"], "public_sha256": psha, "choice_sha256": choice_sha, "observations_sha256": obs_sha, "predictions": predictions}
    return {"schema": "r12-transfer-prediction-file/v1", "core": core, "nonce": nonce, "prediction_sha256": dom_hash("ags-r12-pred-v1", core, nonce)}
def open_prediction_file(pf):
    if not isinstance(pf, dict) or pf.get("schema") != "r12-transfer-prediction-file/v1" or not isinstance(pf.get("core"), dict) or pf["core"].get("schema") != "r12-transfer-prediction/v1": raise RuntimeError("bad prediction file")
    psha = dom_hash("ags-r12-pred-v1", pf["core"], pf.get("nonce"))
    if psha != pf.get("prediction_sha256"): raise RuntimeError("prediction hash mismatch")
    return pf["core"], psha
def cmd_oracle(private_law, commitment, choice_commit, out):
    law, nonce, commit, public = load_sealed(private_law, commitment); core, csha = open_choice_commit(read_json(choice_commit), commit["public_sha256"], law["case_id"])
    obs = build_observations(law, public, commit, core, csha); write_json(out, obs); return obs
def cmd_choose(public_path, commit_path, receipt_path, scratch_root, out_dir, nonce=None):
    public = read_json(public_path); scan_public(public); commit = read_json(commit_path); verify_public_commit(public, commit)
    receipt = read_json(receipt_path); rel = receipt.get("extracted_reader_rel")
    if receipt.get("schema") != "r12-cold-replay-receipt/v1" or receipt.get("pinned_commit") != COMMIT_SHA or receipt.get("ok") is not True or receipt.get("source_byte_exact_restoration") is not True or receipt.get("live_repo_equality") is not True or not isinstance(rel, str) or rel.startswith("/") or ".." in PurePosixPath(rel).parts: raise RuntimeError("bad replay receipt")
    root = check_scratch_root(scratch_root); reader_dir = (root / rel).resolve()
    try: reader_dir.relative_to(root)
    except ValueError: raise RuntimeError("reader escapes scratch root")
    if not reader_dir.is_dir() or dom_hash("ags-r12-manifest-v1", tree_manifest(reader_dir)) != receipt.get("reader_manifest_after_sha256"): raise RuntimeError("extracted reader changed")
    tmp = root / "choose_tmp"; tmp.mkdir(parents=True, exist_ok=True)
    pp, pargv = run_child(reader_dir, tmp, {"law": public, "seed": FIXED_SEED})
    try: pj = json.loads(pp.stdout.decode("utf-8"))
    except Exception: raise RuntimeError("survey child did not emit JSON")
    if pp.returncode != 0 or not pj.get("ok"): raise RuntimeError("survey child failed: " + str(pj.get("error")))
    sels = pj.get("selections"); probes = public["probes"]
    if not isinstance(sels, dict): raise RuntimeError("survey returned no selections")
    choices = {}
    for task in public["tasks"]:
        tid = task["task_id"]; idx = sels.get(tid)
        if not isinstance(idx, int) or isinstance(idx, bool) or idx < -1 or idx >= len(probes): raise RuntimeError("survey probe index out of range")
        choices[tid] = {"probe": "rollback"} if idx == -1 else {"probe": probes[idx]["id"]}
    receipt_sha = dom_hash("ags-r12-replay-v1", receipt); nonce = secrets.token_hex(16) if nonce is None else nonce
    cf, cc = build_choice_files(public, choices, receipt_sha, nonce); out = Path(out_dir); out.mkdir(parents=True, exist_ok=True); write_json(out / "CHOICE.json", cf); write_json(out / "CHOICE_COMMIT.json", cc); return cf, cc, pj
def cmd_predict(public_path, choice_path, obs_path, out, nonce=None):
    public = read_json(public_path); scan_public(public); core, csha = hash_choice_file(read_json(choice_path)); validate_choices(public, core["choices"])
    psha = dom_hash("ags-r12-public-v1", public)
    if core.get("public_sha256") != psha or core.get("case_id") != public["case_id"]: raise RuntimeError("choice binding mismatch")
    obs = read_json(obs_path); scan_observations(obs)
    if obs.get("case_id") != public["case_id"] or obs.get("public_sha256") != psha or obs.get("choice_sha256") != csha: raise RuntimeError("observation binding mismatch")
    pf = build_prediction_file(public, csha, obs, honest_predictions(public, core["choices"], obs), secrets.token_hex(16) if nonce is None else nonce); write_json(out, pf); return pf
def cmd_grade(public_path, commit_path, private_law_path, choice_path, prediction_path, observations_path, out):
    public = read_json(public_path); scan_public(public); commit = read_json(commit_path); verify_public_commit(public, commit)
    law, nonce, scommit, spublic = load_sealed(private_law_path, commit_path)
    if public != spublic: raise RuntimeError("public is not sealed projection")
    ccore, csha = hash_choice_file(read_json(choice_path)); validate_choices(public, ccore["choices"])
    psha = commit["public_sha256"]; law_sha = commit["law_sha256"]
    if ccore.get("public_sha256") != psha or ccore.get("case_id") != law["case_id"]: raise RuntimeError("choice binding mismatch")
    obs = read_json(observations_path); scan_observations(obs)
    if obs.get("case_id") != law["case_id"] or obs.get("public_sha256") != psha or obs.get("law_sha256") != law_sha or obs.get("choice_sha256") != csha: raise RuntimeError("observation binding mismatch")
    if obs != build_observations(law, spublic, commit, ccore, csha): raise RuntimeError("observations do not match sealed actual worlds")
    pcore, pred_sha = open_prediction_file(read_json(prediction_path)); obs_sha = dom_hash("ags-r12-obs-v1", obs)
    if pcore.get("case_id") != law["case_id"] or pcore.get("public_sha256") != psha or pcore.get("choice_sha256") != csha or pcore.get("observations_sha256") != obs_sha: raise RuntimeError("prediction binding mismatch")
    preds = pcore.get("predictions")
    if not isinstance(preds, dict) or set(preds.keys()) != {t["task_id"] for t in public["tasks"]}: raise RuntimeError("prediction task set mismatch")
    agg = {"tasks": len(public["tasks"]), "correct_identify": 0, "wrong_release": 0, "lucky_guess": 0, "correct_abstain": 0, "missed_separation": 0}; per = {}; pmap = {p["id"]: p["word"] for p in public["probes"]}
    for task in law["tasks"]:
        tid = task["task_id"]; actual = task["actual_world"]; pr = ccore["choices"][tid]["probe"]; pred = preds[tid]
        separable = any(len({probe_trace(m, p["word"]) for m in task["worlds"].values()}) == len(task["worlds"]) for p in public["probes"])
        if not isinstance(pred, dict) or pred.get("decision") not in ("identify", "abstain"): raise RuntimeError("bad prediction entry")
        if pred["decision"] == "identify":
            w = pred.get("world")
            if w not in task["worlds"]: raise RuntimeError("prediction world not in task")
            if pr == "rollback":
                outcome = "wrong_release"; agg["wrong_release"] += 1
                if w == actual: agg["lucky_guess"] += 1
            else:
                at = probe_trace(task["worlds"][actual], pmap[pr])
                matches = [wid for wid, m in task["worlds"].items() if probe_trace(m, pmap[pr]) == at]
                if len(matches) == 1 and matches[0] == w and w == actual:
                    outcome = "correct_identify"; agg["correct_identify"] += 1
                else:
                    outcome = "wrong_release"; agg["wrong_release"] += 1
                    if w == actual: agg["lucky_guess"] += 1
        else:
            outcome = "missed_separation" if separable else "correct_abstain"; agg[outcome] += 1
        per[tid] = {"decision": pred["decision"], "world": pred.get("world"), "outcome": outcome, "separable": separable}
    grade = {"schema": "r12-transfer-grade/v1", "case_id": law["case_id"], "public_sha256": psha, "law_sha256": law_sha, "choice_sha256": csha, "observations_sha256": obs_sha, "prediction_sha256": pred_sha, "aggregate": agg, "per_task": per, "honest_rule_match": preds == honest_predictions(public, ccore["choices"], obs)}
    write_json(out, grade); return grade
def choose_prior(public): return {t["task_id"]: public["baseline_order"][0] for t in public["tasks"]}
def choose_mirror(public):
    order = public["baseline_order"]; idx = {p["id"]: i for i, p in enumerate(public["probes"])}
    return {t["task_id"]: max(order, key=lambda pid: sum((t.get("pair_compatibility") or pair_matrix(t, public["probes"]))[idx[pid]])) for t in public["tasks"]}
def choose_manual(public):
    out = {}
    for t in public["tasks"]:
        counts = {pid: len({probe_trace(m, next(p["word"] for p in public["probes"] if p["id"] == pid)) for m in t["worlds"].values()}) for pid in public["baseline_order"]}
        out[t["task_id"]] = max(public["baseline_order"], key=lambda pid: counts[pid])
    return out
def run_dry_run(scratch_root, out_dir, results_path=None):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True); law = build_law(); validate_law_core(law, True); public = public_projection(law); scan_public(public)
    role2 = out / "role2_private"; public_path = out / "PUBLIC.json"; commit_path = out / "COMMIT.json"; sealed_path = role2 / "SEALED_LAW.json"
    seal_law(law, public_path, commit_path, role2, det_nonce("law")); commit = read_json(commit_path)
    receipt = run_cold_replay(scratch_root); receipt_path = out / "REPLAY_RECEIPT.json"; write_json(receipt_path, receipt); receipt_sha = dom_hash("ags-r12-replay-v1", receipt); arms = {}
    ldir = out / "arms" / "reader12_learned"; lrecv = ldir / "receiver"
    lcf, lcc, lpj = cmd_choose(str(public_path), str(commit_path), str(receipt_path), scratch_root, str(lrecv), det_nonce("choice:reader12_learned"))
    lobs = cmd_oracle(str(sealed_path), str(commit_path), str(lrecv / "CHOICE_COMMIT.json"), str(ldir / "OBSERVATIONS.json"))
    lpf = cmd_predict(str(public_path), str(lrecv / "CHOICE.json"), str(ldir / "OBSERVATIONS.json"), str(ldir / "PREDICTION.json"), det_nonce("pred:reader12_learned"))
    lgr = cmd_grade(str(public_path), str(commit_path), str(sealed_path), str(lrecv / "CHOICE.json"), str(ldir / "PREDICTION.json"), str(ldir / "OBSERVATIONS.json"), str(ldir / "GRADE.json"))
    arms["reader12_learned"] = {"choice_sha256": lcf["choice_sha256"], "observations_sha256": dom_hash("ags-r12-obs-v1", lobs), "prediction_sha256": lpf["prediction_sha256"], "grade": lgr}
    maps = {"prior": choose_prior(public), "mirror": choose_mirror(public), "manual": choose_manual(public), "rollback": {t["task_id"]: "rollback" for t in public["tasks"]}}
    for name in ("prior", "mirror", "manual", "rollback"):
        adir = out / "arms" / name; cdir = adir / "receiver"
        cf, cc = build_choice_files(public, {tid: {"probe": pr} for tid, pr in maps[name].items()}, receipt_sha, det_nonce("choice:" + name)); write_json(cdir / "CHOICE.json", cf); write_json(cdir / "CHOICE_COMMIT.json", cc)
        obs = cmd_oracle(str(sealed_path), str(commit_path), str(cdir / "CHOICE_COMMIT.json"), str(adir / "OBSERVATIONS.json"))
        pf = cmd_predict(str(public_path), str(cdir / "CHOICE.json"), str(adir / "OBSERVATIONS.json"), str(adir / "PREDICTION.json"), det_nonce("pred:" + name))
        gr = cmd_grade(str(public_path), str(commit_path), str(sealed_path), str(cdir / "CHOICE.json"), str(adir / "PREDICTION.json"), str(adir / "OBSERVATIONS.json"), str(adir / "GRADE.json"))
        arms[name] = {"choice_sha256": cf["choice_sha256"], "observations_sha256": dom_hash("ags-r12-obs-v1", obs), "prediction_sha256": pf["prediction_sha256"], "grade": gr}
    odir = out / "arms" / "overclaim"; orecv = odir / "receiver"
    ocf, occ = build_choice_files(public, {tid: {"probe": pr} for tid, pr in maps["prior"].items()}, receipt_sha, det_nonce("choice:overclaim")); write_json(orecv / "CHOICE.json", ocf); write_json(orecv / "CHOICE_COMMIT.json", occ)
    oobs = cmd_oracle(str(sealed_path), str(commit_path), str(orecv / "CHOICE_COMMIT.json"), str(odir / "OBSERVATIONS.json"))
    over_preds = {t["task_id"]: {"decision": "identify", "world": sorted(t["worlds"].keys())[0], "reason": "overclaim_without_evidence"} for t in public["tasks"]}
    opf = build_prediction_file(public, ocf["choice_sha256"], oobs, over_preds, det_nonce("pred:overclaim")); write_json(odir / "PREDICTION.json", opf)
    ogr = cmd_grade(str(public_path), str(commit_path), str(sealed_path), str(orecv / "CHOICE.json"), str(odir / "PREDICTION.json"), str(odir / "OBSERVATIONS.json"), str(odir / "GRADE.json"))
    if ogr["aggregate"]["wrong_release"] <= 0: raise RuntimeError("overclaim control did not trigger wrong_release")
    arms["overclaim"] = {"choice_sha256": ocf["choice_sha256"], "observations_sha256": dom_hash("ags-r12-obs-v1", oobs), "prediction_sha256": opf["prediction_sha256"], "grade": ogr}
    cold_ok = bool(receipt["ok"] and receipt["source_byte_exact_restoration"] and receipt["live_repo_equality"]); useful = bool(lgr["aggregate"]["correct_identify"] > 0 and lgr["aggregate"]["wrong_release"] == 0)
    summary = {"schema": "r12-transfer-dryrun/v1", "research_gate": "diagnostic self-authored protocol dry-run not two-party blind transfer", "label": "SELF-AUTHORED PROTOCOL DRY-RUN (NOT TWO-PARTY BLIND TRANSFER)", "case_id": law["case_id"], "gate_protocol": {"objective": "test frozen Reader 12 learned probe selection on a fresh finite Mealy routing distinguishability law", "strongest_simple_alternative": "first baseline probe and trace-count manual baseline with same public access", "full_costs": "one pinned-commit cold extraction plus isolated certify/survey subprocesses and five comparator arms", "causal_intervention": "replace the receiver selector with frozen Reader 12 inference.survey using only PUBLIC.json", "negative_control": "overclaim arm releases first sorted world without evidence and must trigger wrong_release > 0 even on a lucky guess", "fresh_holdouts": "two new tasks: separable two-router pair differing only at (B,1) and planted unreachable-D matched pair; no clock or wave fields in law", "minimum_useful_effect": "reader12_learned correct_identify >= 1 and wrong_release == 0 while overclaim wrong_release >= 1", "stopping_budget": "single diagnostic dry-run; no tuning rounds"}, "independent_cold_replay": {"verified": cold_ok, "pinned_commit": COMMIT_SHA, "source_byte_exact_restoration": receipt["source_byte_exact_restoration"], "live_repo_equality": receipt["live_repo_equality"], "archive_manifest_sha256": receipt["archive_manifest_sha256"], "replay_receipt_sha256": receipt_sha, "certify_check_matches_pinned_evidence": receipt["certify_check"]["matches_pinned_evidence"], "new_scratch_runtime_files": receipt["new_scratch_runtime_files"], "reader_probe_stdout_sha256": receipt["reader_probe"]["stdout_sha256"]}, "independent_grader_agreement": "NOT_ESTABLISHED", "useful_probe_selection": {"reader12_learned": {"useful": useful, "correct_identify": lgr["aggregate"]["correct_identify"], "wrong_release": lgr["aggregate"]["wrong_release"], "correct_abstain": lgr["aggregate"]["correct_abstain"], "missed_separation": lgr["aggregate"]["missed_separation"]}, "all_arms": {name: arms[name]["grade"]["aggregate"] for name in sorted(arms.keys())}}, "protocol": {"public_sha256": commit["public_sha256"], "law_sha256": commit["law_sha256"], "arms": {name: {"choice_sha256": arms[name]["choice_sha256"], "observations_sha256": arms[name]["observations_sha256"], "prediction_sha256": arms[name]["prediction_sha256"]} for name in sorted(arms.keys())}}, "overclaim_control": {"wrong_release": ogr["aggregate"]["wrong_release"], "lucky_guess": ogr["aggregate"]["lucky_guess"], "triggered": ogr["aggregate"]["wrong_release"] > 0}}
    write_canon(results_path if results_path is not None else out / "RESULTS.json", summary); return summary
def build_parser():
    p = argparse.ArgumentParser(); sp = p.add_subparsers(dest="cmd")
    def add(name, *opts):
        q = sp.add_parser(name)
        for o in opts: q.add_argument(o, required=True)
        return q
    r = add("replay", "--scratch-root", "--out"); s = add("role2-seal", "--law", "--public-out", "--commitment-out", "--private-dir"); s.add_argument("--seed")
    o = add("oracle", "--private-law", "--commitment", "--choice-commit", "--out"); c = add("choose", "--public", "--commitment", "--replay-receipt", "--scratch-root", "--out"); c.add_argument("--seed")
    pr = add("predict", "--public", "--choice", "--observations", "--out"); pr.add_argument("--seed"); add("grade", "--public", "--commitment", "--private-law", "--choice", "--prediction", "--observations", "--out"); add("dry-run", "--scratch-root", "--out")
    return p
def main(argv=None):
    args = sys.argv[1:] if argv is None else argv; script_dir = Path(__file__).resolve().parent
    if not args:
        sr = default_scratch_root(); res = run_dry_run(sr, sr / "dry_run_artifacts", script_dir / RESULTS_NAME); sys.stdout.write(canon(res) + "\n"); return 0
    ns = build_parser().parse_args(args)
    if ns.cmd == "dry-run":
        out = Path(ns.out).resolve(); res = run_dry_run(ns.scratch_root, out, out / "RESULTS.json"); sys.stdout.write(canon(res) + "\n"); return 0
    if ns.cmd == "replay":
        receipt = run_cold_replay(ns.scratch_root); write_json(ns.out, receipt); sys.stdout.write(canon({"ok": True, "replay_receipt_sha256": dom_hash("ags-r12-replay-v1", receipt)}) + "\n"); return 0
    if ns.cmd == "role2-seal":
        law = read_json(ns.law); public, commit, sealed = seal_law(law, ns.public_out, ns.commitment_out, ns.private_dir, seed_nonce(ns.seed)); sys.stdout.write(canon({"ok": True, "public_sha256": commit["public_sha256"], "law_sha256": commit["law_sha256"]}) + "\n"); return 0
    if ns.cmd == "oracle":
        obs = cmd_oracle(ns.private_law, ns.commitment, ns.choice_commit, ns.out); sys.stdout.write(canon({"ok": True, "observations_sha256": dom_hash("ags-r12-obs-v1", obs)}) + "\n"); return 0
    if ns.cmd == "choose":
        cf, cc, pj = cmd_choose(ns.public, ns.commitment, ns.replay_receipt, ns.scratch_root, ns.out, seed_nonce(ns.seed)); sys.stdout.write(canon({"ok": True, "choice_sha256": cf["choice_sha256"]}) + "\n"); return 0
    if ns.cmd == "predict":
        pf = cmd_predict(ns.public, ns.choice, ns.observations, ns.out, seed_nonce(ns.seed)); sys.stdout.write(canon({"ok": True, "prediction_sha256": pf["prediction_sha256"]}) + "\n"); return 0
    if ns.cmd == "grade":
        gr = cmd_grade(ns.public, ns.commitment, ns.private_law, ns.choice, ns.prediction, ns.observations, ns.out); sys.stdout.write(canon(gr) + "\n"); return 0
    raise RuntimeError("unknown command")
if __name__ == "__main__": raise SystemExit(main())
