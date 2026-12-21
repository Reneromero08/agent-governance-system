"""FRAME: calibration
CARRIER: catalytic_tape
REPRO: ../../../.venv-linux/bin/python -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_wave44a_research_gate_meta_audit.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Quantitative meta-audit of all registered Research-Gate trials and recent Compass diagnostic reports to isolate the structural regime separating ELIGIBLE_FOR_REVIEW from STOP_LOCAL_TUNING
BRANCH_STATUS: OPEN
OFF_MOONSHOT: repository meta-audit over registered JSON gates and markdown headers
Research-Gate: diagnostic meta-audit of registered Lab Research-Gate outcomes
"""
import hashlib, json, math, re, sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
LAB = HERE.parents[4]
GATES = LAB / "_research" / "gates"
OUT = HERE / "compass_wave44a_research_gate_meta_audit_results.json"
LANES = ("b5-recursive", "compass-counterfactual", "compass-gauge", "compass-semiosis", "observer-geometry", "observer-minimum")
REPORTS = ("motifs.md", "grain.md", "lantern.md", "tally.md", "fusion.md", "splice.md", "rotor.md", "kinship.md", "weave.md", "orbit.md")
REGIMES = ("equal_access_speed_race", "structural_separation_max", "other")
STATUSES = ("ELIGIBLE_FOR_REVIEW", "STOP_LOCAL_TUNING", "PLANNED")
BASES = (HERE, LAB, LAB / "_research", LAB.parent, LAB.parents[1])
SIG = ("signal", "signal_observed", "s", "snr_signal")
NOISE = ("noise", "noise_observed", "n")
CAND = ("cand", "candidate", "treatment", "arm_cand", "candidate_value")
BASE = ("base", "baseline", "control", "arm_base", "baseline_value")
UNC = ("unc", "uncertainty", "uncertainty_abs", "ci_half", "half_width", "err")
VALID = ("valid", "is_valid", "ok")

sys.path.insert(0, str(LAB))
try:
    import _tools.research_gate as rg
except Exception:
    rg = None

def jload(p):
    try: return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception: return None
def num(x):
    if isinstance(x, dict) and "value" in x: x = x["value"]
    if isinstance(x, bool) or x is None: return None
    try: v = float(x)
    except (TypeError, ValueError): return None
    return v if math.isfinite(v) else None
def txt(x):
    return "" if x is None else (x if isinstance(x, str) else json.dumps(x, sort_keys=True, ensure_ascii=True))
def asc(x):
    return str(x).encode("ascii", "backslashreplace").decode("ascii")
def relpath(p):
    try: return Path(p).resolve().relative_to(LAB).as_posix()
    except Exception: return None
def pick(row, keys):
    for k in keys:
        if k in row and row[k] is not None: return row[k]
    return None
def to_bool(v):
    if isinstance(v, bool): return v
    if isinstance(v, (int, float)): return bool(v)
    return str(v).strip().lower() in ("1", "true", "yes", "y", "ok", "pass", "valid")
def rows_from(obj):
    if isinstance(obj, list): return obj if all(isinstance(x, dict) for x in obj) else None
    if not isinstance(obj, dict): return None
    if isinstance(obj.get("rows"), list): return obj["rows"]
    if isinstance(obj.get("rows"), dict):
        return [{"case": k, **v} for k, v in sorted(obj["rows"].items()) if isinstance(v, dict)]
    for k in ("evidence", "pairs", "data", "observations"):
        if isinstance(obj.get(k), (dict, list)):
            r = rows_from(obj[k])
            if r is not None: return r
    return None
def resolve_path(ref, bases):
    if not isinstance(ref, str) or not ref.strip(): return None
    p = Path(ref.strip())
    for q in ([p] if p.is_absolute() else [b / p for b in bases]):
        q = q if q.suffix else q.with_suffix(".json")
        if q.is_file(): return q
    return None
def field(plan, result, key):
    v = plan.get(key)
    if v is None and isinstance(plan.get("caps"), dict): v = plan["caps"].get(key)
    return v if v is not None or not isinstance(result, dict) else result.get(key)
def plan_prefix(plan):
    if plan.name.endswith(".plan.json"): return plan.name[:-10]
    return plan.parent.name if plan.name == "plan.json" else None

def discover_plans():
    paths = set()
    if GATES.is_dir():
        paths.update(GATES.rglob("*.plan.json"))
        paths.update(GATES.rglob("plan.json"))
        paths.update(GATES.rglob("*.stop.json"))
    found = {}
    for p in sorted(paths):
        parts = p.relative_to(GATES).parts
        lane = next((x for x in parts if x in LANES), parts[0] if len(parts) > 1 else p.parent.name)
        if p.name == "plan.json": stem = p.parent.name
        elif p.name.endswith(".plan.json"): stem = p.name[:-10]
        elif p.name.endswith(".stop.json"): stem = p.name[:-10]
        else: stem = p.stem
        tid = stem
        for sep in ("-", "_"):
            if tid.startswith(lane + sep): tid = tid[len(lane) + 1:]
        key = (lane, tid or p.parent.name)
        if key not in found or p.name.endswith(".plan.json"):
            found[key] = p
    return sorted(found.items(), key=lambda kv: (kv[0][0], kv[0][1]))
def find_result(plan, plan_data):
    prefix = plan_prefix(plan)
    refs = [plan_data.get(k) for k in ("result", "result_file", "result_path")] if isinstance(plan_data, dict) else []
    cands = [r for r in refs if isinstance(r, str)]
    if prefix: cands.append(prefix + ".result.json")
    cands.append("result.json")
    for c in cands:
        p = resolve_path(c, (plan.parent,) + BASES)
        if p: return p
    return None
def embedded_evidence(obj):
    if not isinstance(obj, dict): return None
    for k in ("evidence", "pairs", "data"):
        v = obj.get(k)
        if isinstance(v, (dict, list)) and rows_from(v) is not None:
            return v if isinstance(v, dict) else {"rows": v}
    return {"rows": obj["rows"]} if isinstance(obj.get("rows"), list) else None
def evidence_refs(obj):
    out = []
    if isinstance(obj, dict):
        for k in ("evidence", "evidence_file", "evidence_path", "pairs", "pairs_file", "pairs_path", "rows_file"):
            v = obj.get(k)
            if isinstance(v, str): out.append(v)
            elif isinstance(v, dict): out += [v[x] for x in ("path", "file", "json") if isinstance(v.get(x), str)]
    return out
def try_evidence(p):
    data = jload(p)
    if rows_from(data) is None: return None, None
    return ({"rows": data} if isinstance(data, list) else data), p
def find_evidence(plan, plan_data, result_data, result_path, tid):
    for obj in (result_data, plan_data):
        emb = embedded_evidence(obj)
        if emb is not None: return emb, None
    prefix = plan_prefix(plan)
    cands = evidence_refs(result_data) + evidence_refs(plan_data)
    names = ["evidence.json", "pairs.json", "evidence.pairs.json"]
    if prefix:
        names = [prefix + ".evidence.json", prefix + ".pairs.json", prefix + ".evidence.pairs.json",
                 prefix + ".pairs.evidence.json", prefix + ".json", prefix + "_evidence.json"] + names
        cands += [str(plan.parent / prefix / x) for x in ("evidence.json", "pairs.json")]
    bases = (plan.parent,) + ((result_path.parent,) if result_path else ()) + BASES
    for c in cands + names:
        p = resolve_path(c, bases)
        if p:
            ev, ep = try_evidence(p)
            if ev is not None: return ev, ep
    for root in (LAB / "_research" / "evidence", LAB / "_research" / "pairs"):
        for p in (sorted(root.rglob("*.json")) if root.is_dir() else ()):
            if p.name.startswith(tid) or p.parent.name == tid:
                ev, ep = try_evidence(p)
                if ev is not None: return ev, ep
    return None, None

def norm_status(v):
    if v is None: return None
    s = str(v).strip().upper().replace("-", "_").replace(" ", "_")
    if s in STATUSES: return s
    if "ELIGIBLE" in s: return "ELIGIBLE_FOR_REVIEW"
    if "STOP" in s: return "STOP_LOCAL_TUNING"
    if "PLAN" in s: return "PLANNED"
    return None
def norm_reasons(v):
    if v is None: return []
    if isinstance(v, str): return [v]
    if isinstance(v, dict):
        for k in ("reasons", "failures"):
            if k in v: return norm_reasons(v[k])
        return [json.dumps(v, sort_keys=True, ensure_ascii=True)]
    return [i if isinstance(i, str) else json.dumps(i, sort_keys=True, ensure_ascii=True) for i in v]
def score_trial(plan, ev):
    fn = getattr(rg, "score", None) if rg is not None else None
    if fn is None or ev is None: return None
    try: raw = fn(plan, ev)
    except Exception: return None
    if isinstance(raw, list):
        return ("ELIGIBLE_FOR_REVIEW", []) if not raw else ("STOP_LOCAL_TUNING", [str(x) for x in raw])
    return None
def holdout_flag(row):
    for k in ("holdout", "is_holdout", "held_out", "heldout", "out_of_sample"):
        if k in row: return to_bool(row[k])
    for k in ("split", "kind", "set", "phase", "sample", "fold", "partition", "role"):
        if row.get(k) is not None: return str(row[k]).strip().lower() in ("holdout", "held_out", "heldout", "test", "validation", "eval")
    return None
def evidence_metrics(plan, ev, result):
    blank = {k: None for k in ("min_signal_observed", "max_noise_observed", "all_valid", "min_raw_delta_directed", "min_net_after_uncertainty", "holdouts_passing_margin")}
    if ev is None: return blank
    rows = rows_from(ev) or []
    direction = str(field(plan, result, "direction") or "").strip().lower()
    sign = -1.0 if direction == "min" else (1.0 if direction == "max" else None)
    min_eff = num(field(plan, result, "min_effect"))
    flags = [holdout_flag(r) if isinstance(r, dict) else False for r in rows]
    if rows and not any(f is not None for f in flags): flags = [True] * len(rows)
    flags = [bool(f) for f in flags]
    sigs, noises, raws, nets, valids, hp = [], [], [], [], [], 0
    for i, row in enumerate(rows):
        if not isinstance(row, dict): valids.append(False); continue
        v = pick(row, VALID); valid = True if v is None else to_bool(v); valids.append(valid)
        s, n = num(pick(row, SIG)), num(pick(row, NOISE))
        if s is not None: sigs.append(s)
        if n is not None: noises.append(n)
        cand, base = num(pick(row, CAND)), num(pick(row, BASE))
        raw = net = None
        if cand is not None and base is not None and sign is not None:
            raw = sign * (cand - base); net = raw - (num(pick(row, UNC)) or 0.0)
            raws.append(raw); nets.append(net)
        if flags[i] and valid and net is not None and (min_eff is None or net >= min_eff): hp += 1
    if num(field(plan, result, "holdout_count")) == 0: hp = 0
    return {"min_signal_observed": min(sigs) if sigs else None, "max_noise_observed": max(noises) if noises else None,
            "all_valid": bool(rows) and all(valids) and len(valids) == len(rows),
            "min_raw_delta_directed": min(raws) if raws else None, "min_net_after_uncertainty": min(nets) if nets else None,
            "holdouts_passing_margin": hp}
def classify_regime(plan):
    direction = str(field(plan, None, "direction") or "").strip().lower()
    base = (txt(plan.get("baseline")) + " " + txt(plan.get("baseline_reason"))).lower()
    if direction == "min" and any(x in base for x in ("same", "equal access", "fastest")): return "equal_access_speed_race"
    if direction == "max":
        cand = (txt(plan.get("candidate")) + " " + txt(plan.get("intervention"))).strip().lower()
        ms = num(field(plan, None, "min_signal"))
        if (ms is not None and ms >= 39) or (cand and any(x in base for x in ("erasure", "erase", "erased", "blind", "blinded", "deletion", "deleted"))):
            return "structural_separation_max"
    return "other"
def fallback(plan, result, ev, metrics):
    if isinstance(result, dict):
        st = norm_status(result.get("status") or result.get("verdict"))
        if st: return st, norm_reasons(result.get("reasons") or result.get("failures"))
    if result is None: return "PLANNED", []
    if ev is None: return "STOP_LOCAL_TUNING", ["missing evidence"]
    rs = []
    if metrics["all_valid"] is not True: rs.append("invalid evidence")
    sig, obs = num(field(plan, result, "min_signal")), metrics["min_signal_observed"]
    if sig is not None and obs is not None and obs < sig: rs.append("min_signal_observed below min_signal")
    eff, raw, net = num(field(plan, result, "min_effect")), metrics["min_raw_delta_directed"], metrics["min_net_after_uncertainty"]
    if eff is not None and ((raw is not None and raw < eff) or (net is not None and net < eff)): rs.append("directed net effect below min_effect")
    hc = num(field(plan, result, "holdout_count"))
    if hc and (metrics["holdouts_passing_margin"] or 0) < hc: rs.append("holdout margin failures")
    return ("STOP_LOCAL_TUNING" if rs else "ELIGIBLE_FOR_REVIEW"), rs

TRIAL_TEXT = []
def build_trial(path_lane, path_id, plan_path):
    plan = jload(plan_path); plan = plan if isinstance(plan, dict) else {}
    stop_path = plan_path if plan_path.name.endswith(".stop.json") else (plan_path.parent / (plan_prefix(plan_path) + ".stop.json") if plan_prefix(plan_path) else None)
    stop_data = jload(stop_path) if (stop_path is not None and stop_path.is_file()) else None
    result_path = None if plan_path.name.endswith(".stop.json") else find_result(plan_path, plan)
    result = jload(result_path) if result_path else None
    result = result if isinstance(result, dict) else None
    lane = str(plan.get("lane") or path_lane); pid = str(plan.get("id") or plan.get("trial") or path_id)
    if pid.startswith(lane + "/"): pid = pid[len(lane) + 1:]
    ev, ev_path = find_evidence(plan_path, plan, result, result_path, path_id)
    metrics = evidence_metrics(plan, ev, result)
    if isinstance(stop_data, dict):
        got = ("STOP_LOCAL_TUNING", [str(stop_data.get("reason") or "stopped")])
    else:
        got = score_trial(plan, ev) if (ev is not None and result is not None) else None
    if got is None: got = fallback(plan, result, ev, metrics)
    status, reasons = got
    if not reasons and isinstance(result, dict): reasons = norm_reasons(result.get("reasons") or result.get("failures"))
    vals = {k: field(plan, result, k) for k in ("direction", "min_effect", "min_signal", "trial_limit", "holdout_count")}
    trial = {"lane": lane, "id": pid, "status": status, "caps": plan.get("caps"), "reasons": reasons,
             "regime": classify_regime(plan), "plan_file": relpath(plan_path), "result_file": relpath(result_path),
             "evidence_file": relpath(ev_path), **vals, **metrics}
    corpus = json.dumps(plan, sort_keys=True, ensure_ascii=True)
    if result is not None: corpus += " " + json.dumps(result, sort_keys=True, ensure_ascii=True)
    if ev is not None: corpus += " " + json.dumps(ev, sort_keys=True, ensure_ascii=True)
    TRIAL_TEXT.append((lane + "/" + pid, corpus))
    return trial

def empty_bucket():
    return {"total_trials": 0, "eligible_count": 0, "stopped_count": 0, "planned_count": 0,
            "regime_breakdown": {r: 0 for r in REGIMES}, "weak_intervention_stops": 0,
            "small_effect_stops": 0, "valid_failures": 0, "eligible_ids": []}
def add_bucket(b, t):
    b["total_trials"] += 1; b["regime_breakdown"][t["regime"]] += 1
    st, rs = t["status"], " ".join(str(x).lower() for x in t["reasons"])
    if st == "ELIGIBLE_FOR_REVIEW":
        b["eligible_count"] += 1; b["eligible_ids"].append(t["lane"] + "/" + t["id"])
    elif st == "PLANNED": b["planned_count"] += 1
    elif st == "STOP_LOCAL_TUNING":
        b["stopped_count"] += 1
        sig, obs = num(t["min_signal"]), t["min_signal_observed"]
        weak = (sig is not None and obs is not None and obs < sig) or t["all_valid"] is False
        if weak or any(x in rs for x in ("signal", "valid", "intervention")): b["weak_intervention_stops"] += 1
        eff, raw, net = num(t["min_effect"]), t["min_raw_delta_directed"], t["min_net_after_uncertainty"]
        small = eff is not None and ((raw is not None and raw < eff) or (net is not None and net < eff))
        if small or any(x in rs for x in ("effect", "margin", "delta", "net", "noise", "uncert")): b["small_effect_stops"] += 1
        if t["all_valid"] is False: b["valid_failures"] += 1

def find_reports_dir():
    for c in (HERE / "knowability_reports", HERE.parent / "knowability_reports", HERE.parent.parent / "knowability_reports"):
        if c.is_dir(): return c
    base = LAB / "active" / "birth_of_a_compass"
    for c in (sorted(base.rglob("knowability_reports")) if base.is_dir() else ()):
        if c.is_dir(): return c
    return HERE / "knowability_reports"
def inspect_reports():
    d = find_reports_dir(); out = []; ids = {tid for tid, _ in TRIAL_TEXT}
    for name in REPORTS:
        p = d / name; exists = p.is_file()
        rec = {"name": name, "path": relpath(p), "exists": exists, "sha256": None, "off_moonshot": False,
               "research_gate_line": None, "registered_gate": False, "registered_trials": []}
        if exists:
            raw = p.read_bytes(); text = raw.decode("utf-8", "replace"); rec["sha256"] = hashlib.sha256(raw).hexdigest()
            rec["off_moonshot"] = bool(re.search(r"(?mi)^[ \t]*OFF_MOONSHOT[ \t]*:", text))
            m = re.search(r"(?mi)^[ \t]*(Research-Gate[ \t]*:[^\r\n]*)", text)
            line = m.group(1).strip() if m else None; rec["research_gate_line"] = line
            stem = name[:-3] if name.endswith(".md") else name
            pn = re.compile(r"(?i)(?<![A-Za-z0-9_-])" + re.escape(name) + r"(?![A-Za-z0-9_-])")
            pk = re.compile(r"(?i)knowability_reports/" + re.escape(stem) + r"(?:_pairs|_stream|_proof|\.)")
            hits = {tid for tid, corpus in TRIAL_TEXT if pn.search(corpus) or pk.search(corpus)}
            if line: hits.update(x for x in re.findall(r"[a-z0-9-]+/\d{3}", line.lower()) if x in ids)
            rec["registered_trials"] = sorted(hits); rec["registered_gate"] = bool(hits)
        out.append(rec)
    return d, out

def main():
    trials = [build_trial(lane, tid, p) for (lane, tid), p in discover_plans()]
    lanes = {}; totals = empty_bucket()
    for t in trials:
        add_bucket(lanes.setdefault(t["lane"], empty_bucket()), t); add_bucket(totals, t)
    for b in list(lanes.values()) + [totals]: b["eligible_ids"].sort()
    regime_x_status = {r: {s: 0 for s in STATUSES} for r in REGIMES}
    for t in trials:
        regime_x_status[t["regime"]][t["status"]] += 1
    report_dir, reports = inspect_reports()
    payload = {"schema": "compass_wave44a_research_gate_meta_audit_v1", "lab": "THOUGHT/LAB",
               "gate_dir": "_research/gates", "research_gate_imported": rg is not None,
               "lane_summary": lanes, "totals": totals, "regime_x_status": regime_x_status,
               "stop_reason_flags_note": "weak_intervention_stops and small_effect_stops are non-exclusive diagnostic flags (one stopped trial may trigger both).",
               "trials": trials,
               "diagnostic_report_dir": relpath(report_dir), "diagnostic_reports": reports}
    OUT.write_text(json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=True) + "\n", encoding="ascii")
    print("LANE SUMMARY")
    fmt = "{:<24} {:>3} {:>4} {:>4} {:>4} {:>3} {:>3} {:>3} {:>4} {:>5} {:>5}"
    print(fmt.format("lane", "n", "elig", "stop", "plan", "eq", "sep", "oth", "weak", "small", "vfail"))
    order = [x for x in LANES if x in lanes] + sorted(x for x in lanes if x not in LANES)
    for label in order + ["TOTAL"]:
        b = totals if label == "TOTAL" else lanes[label]; rb = b["regime_breakdown"]
        print(fmt.format(asc(label)[:24], b["total_trials"], b["eligible_count"], b["stopped_count"], b["planned_count"],
                         rb["equal_access_speed_race"], rb["structural_separation_max"], rb["other"],
                         b["weak_intervention_stops"], b["small_effect_stops"], b["valid_failures"]))
    print("DIAGNOSTIC REPORTS"); print("{:<12} {:<16} {:<5} {:<10} {}".format("file", "sha256", "off", "registered", "Research-Gate"))
    for r in reports:
        print("{:<12} {:<16} {:<5} {:<10} {}".format(asc(r["name"]), (r["sha256"] or "-")[:16], str(r["off_moonshot"]),
              "yes" if r["registered_gate"] else "no", asc(r["research_gate_line"] or "-")[:64]))
    print("OUT {} ({} trials, {} reports)".format(asc(relpath(OUT)), len(trials), len(reports)))

if __name__ == "__main__":
    main()
