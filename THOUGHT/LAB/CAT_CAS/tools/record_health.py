"""Record health scan for the wall dynamics programme (tool, not an experiment).

FRAME: readout

Scans the experiment index, the ledger, the live state, and the control state.
Writes goals/EXPERIMENT_MANIFEST.json and goals/RECORD_HEALTH.json unless --check.
Default exits 0 and prints one line. --strict exits 1 on a real record
inconsistency (orphan prereg, missing E116+ pairing, corrupted ledger header,
duplicate sections, stale live phase, missing control frontier).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
LAB = TOOLS.parent
WALL = LAB / "active/c_wall_0_dihedral/wall_and_dynamics_audit"
EXP = WALL / "experiments"
REP = WALL / "reports"
GOALS = WALL / "goals"
LEDGER = REP / "FINAL_WALL_REPORT.md"
SOK = WALL / "STATE_OF_KNOWLEDGE.md"
STATE = GOALS / "SMALL_WALL_STATE.md"
CONTROL = LAB / "control/current_state.json"
MANIFEST = GOALS / "EXPERIMENT_MANIFEST.json"
OUT = GOALS / "RECORD_HEALTH.json"

E_PY = re.compile(r"^E(\d+)(?:_|\.|$)")
REPORT = re.compile(r"^REPORT_E(\d+)", re.IGNORECASE)
PREREG_RE = re.compile(r"^PREREG_E(\d+)", re.IGNORECASE)
JSON_RE = re.compile(r"^E(\d+)(?:_|\.|$)")


def _numbers(directory: Path, pattern: re.Pattern[str], suffix: str):
    out = {}
    if not directory.exists():
        return out
    for p in sorted(directory.glob(f"*{suffix}")):
        m = pattern.match(p.name)
        if m:
            out.setdefault(int(m.group(1)), []).append(p.name)
    return out


def _read(path: Path):
    return path.read_text() if path.exists() else ""


def _carrier_of(path: Path) -> str:
    text = path.read_text(encoding="utf-8", errors="replace")
    m = re.search(r'^\s*(?:"""|\'\'\')(.*?)(?:"""|\'\'\')', text, re.S | re.M)
    doc = m.group(1) if m else ""
    c = re.search(r"^CARRIER:\s*([a-z_]+)", doc, re.M)
    return c.group(1) if c else "unknown"


# Require the cited passage before crediting a shared report.
GROUPED = {
    217: ("REPORT_E215_QPE_TAPE.md", "48-qubit packed tape was cancelled"),
    219: ("REPORT_E215_QPE_TAPE.md", "experiments/E219_qpe_c.py"),
    220: ("REPORT_E221_ADELIC.md", "E220 label correction"),
    223: ("REPORT_E222_EH.md", "experiments/E223_eh_short_dlp.py"),
    233: ("REPORT_E232_QROM.md", "Correction (E233)"),
}


def report_digest():
    """Bind the summary to report contents regardless of checkout timestamps."""
    digest = hashlib.sha256()
    for path in sorted(REP.glob("REPORT_E*.md")):
        digest.update(path.name.encode("utf-8") + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def report_routes(reports):
    grouped = {e: name for e, (name, marker) in GROUPED.items()
               if e not in reports and marker in _read(REP / name)}
    native = {}
    sources = ["hw/e231_wmul.c", "hw/e231_traj.c"]
    report = _read(REP / "REPORT_E231_WMUL.md")
    if 231 in reports and all((EXP / name).is_file() and Path(name).name in report
                              for name in sources):
        native[231] = sources
    return grouped, native


def build():
    py = _numbers(EXP, E_PY, ".py")
    reports = _numbers(REP, REPORT, ".md")
    preregs = _numbers(GOALS, PREREG_RE, ".md")
    jsons = _numbers(EXP, JSON_RE, ".json")
    carriers: dict[str, int] = {}
    for names in py.values():
        for name in names:
            c = _carrier_of(EXP / name)
            carriers[c] = carriers.get(c, 0) + 1
    all_e = set(py) | set(reports) | set(preregs)
    latest = max(all_e) if all_e else 0
    issues = []
    warnings = []

    ledger_text = _read(LEDGER)
    m = re.search(r"Evidence:\*\*\s+(\d+)\s+experiments,\s+(\d+)\s+checks,\s+(\d+)\s+pass",
                  ledger_text)
    ledger = ({"experiments": int(m.group(1)), "checks": int(m.group(2)),
               "pass": int(m.group(3))} if m else None)

    headers = re.findall(r"^## (6[a-z]+)\.\s*(.*)$", ledger_text, re.MULTILINE)
    seven = ledger_text.count("## 7.")
    head = ledger_text.split("## 1.", 1)[0]
    if "## 6" in head:
        issues.append("ledger header contains a 6xx section (offset corruption)")
    names = [h[0] for h in headers]
    if len(names) != len(set(names)):
        issues.append("duplicate 6xx section headers")
    if seven != 1:
        issues.append(f"expected one ## 7, found {seven}")
    if headers:
        last_name, last_title = headers[-1]
        pos7 = ledger_text.find("## 7.")
        pos6 = ledger_text.rfind("## 6")
        if pos7 >= 0 and pos6 > pos7:
            issues.append("a 6xx section appears after ## 7")
        if f"E{latest}" not in last_title:
            issues.append(f"last 6xx section ({last_name}) does not name E{latest}")

    phase_e = None
    phase_name = None
    sm = _read(STATE)
    pm = re.search(r"Current phase:\*\*\s*`(E(\d+)_[A-Z0-9_]+)`", sm)
    if pm:
        phase_name = pm.group(1)
        phase_e = int(pm.group(2))
    if phase_e is not None and phase_e != latest:
        issues.append(f"SMALL_WALL_STATE phase E{phase_e} != latest E{latest}")

    sok_date = None
    sokm = re.search(r"Last updated:\s*(\d{4}-\d{2}-\d{2})", _read(SOK))
    if sokm:
        sok_date = sokm.group(1)
    if not sok_date:
        issues.append("SOK last updated date missing")
    reviewed = re.search(r"^Report inventory SHA-256: `([a-f0-9]{64})`", _read(SOK), re.M)
    if not reviewed or reviewed.group(1) != report_digest():
        issues.append("SOK report inventory changed. Review the reports before updating the digest.")

    control = {}
    control_date = None
    try:
        control = json.loads(_read(CONTROL) or "{}")
        control_date = control.get("state_date")
        ids = [f.get("id", "") for f in control.get("active_frontiers", [])]
        if not any(str(i).startswith("WALL_AND_DYNAMICS") for i in ids):
            issues.append("control state has no WALL_AND_DYNAMICS frontier")
        if control_date and sok_date and control_date < sok_date:
            warnings.append(f"control state {control_date} older than SOK {sok_date}")
    except Exception as exc:
        warnings.append(f"control state unreadable: {exc}")

    superseded = []
    for e in sorted(preregs):
        if e in py or e in reports:
            continue
        text = " ".join(_read(GOALS / name) for name in preregs[e])
        if "SUPERSEDED" in text.upper():
            superseded.append(e)
        else:
            issues.append(f"orphan prereg E{e}: no experiment, report, or SUPERSEDED mark")

    grouped, native = report_routes(reports)
    for e in sorted(py):
        if e >= 116 and e not in reports and e not in grouped:
            issues.append(f"E{e}: experiment .py without REPORT")
    for e in sorted(reports):
        if e >= 116 and e not in py and e not in native:
            issues.append(f"E{e}: report without experiment source")

    distinct_e = len(all_e)
    if ledger and ledger["experiments"] != distinct_e:
        warnings.append(f"ledger experiments {ledger['experiments']} != distinct E {distinct_e} "
                        "(sub-bricks/probes may explain)")
    checks_indexed = 0
    for e, names in jsons.items():
        for name in names:
            try:
                d = json.loads((EXP / name).read_text())
                checks_indexed += len(d.get("checks", []))
            except Exception:
                pass

    scratch = {
        "experiments": len(list((EXP / "_scratch").glob("*"))) if (EXP / "_scratch").exists() else 0,
        "probes": len(list((GOALS / "_probes").glob("*"))) if (GOALS / "_probes").exists() else 0,
    }

    return {
        "latest": latest,
        "ledger": ledger,
        "phase": phase_e,
        "phase_name": phase_name,
        "sok_date": sok_date,
        "control_date": control_date,
        "control_frontier": any(str(f.get("id", "")).startswith("WALL_AND_DYNAMICS")
                                for f in control.get("active_frontiers", [])),
        "index": {"py": len(py), "reports": len(reports), "preregs": len(preregs),
                  "json": len(jsons), "distinct_e": distinct_e,
                  "checks_indexed": checks_indexed},
        "carriers": carriers,
        "superseded": superseded,
        "scratch": scratch,
        "issues": issues,
        "warnings": warnings,
        "grouped_reports": grouped,
        "native_sources": native,
        "numbers": {"py": sorted(py), "reports": sorted(reports),
                    "preregs": sorted(preregs), "json": sorted(jsons)},
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--check", action="store_true", help="scan without writing")
    ap.add_argument("--report-digest", action="store_true", help="print the report hash without writing")
    args = ap.parse_args()
    if args.report_digest:
        print(report_digest())
        return 0
    s = build()
    if not args.check:
        MANIFEST.write_text(json.dumps(s, indent=2) + "\n")
        OUT.write_text(json.dumps(s, indent=2) + "\n")
    ledger = s["ledger"] or {}
    status = "OK" if not s["issues"] else f"{len(s['issues'])} ISSUE(S)"
    print(f"RECORD HEALTH: E{s['latest']} | ledger "
          f"{ledger.get('experiments', '?')}/{ledger.get('checks', '?')}/"
          f"{ledger.get('pass', '?')} | py {s['index']['py']} "
          f"reports {s['index']['reports']} preregs {s['index']['preregs']} | "
          f"super {s['superseded']} | {status} | warnings {len(s['warnings'])}")
    for issue in s["issues"]:
        print(f"  ISSUE: {issue}")
    if s.get("carriers"):
        line = " ".join(f"{k}={v}" for k, v in sorted(s["carriers"].items()))
        print(f"  carriers: {line}")
    for warning in s["warnings"]:
        print(f"  WARN: {warning}")
    if args.strict and s["issues"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
