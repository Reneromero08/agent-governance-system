#!/usr/bin/env python3
"""
Skill: formalgen-verify

Verify THOUGHT/LAB/FORMALGEN mechanism consistency through an explicit
subprocess contract boundary (ARCH-001): the Lab CLI is executed as a child
process, never imported.

Contract-style wrapper:
  python run.py <input.json> <output.json>
"""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from CAPABILITY.TOOLS.agents.skill_runtime import ensure_canon_compat

try:
    from CAPABILITY.TOOLS.utilities.guarded_writer import GuardedWriter
except ImportError:
    GuardedWriter = None


CLI_REL_PATH = "THOUGHT/LAB/FORMALGEN/cli.py"
VALID_ACTIONS = ("check", "graph", "certify")
DEFAULT_ACTION = "certify"
CLI_TIMEOUT_SECONDS = 60
EXIT_CLI_MISSING = 127
EXIT_TIMEOUT = 124
EXIT_INVALID_REQUEST = 2


def _load_json(path: Path) -> Dict[str, Any]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict):
        raise ValueError("input must be a JSON object")
    return obj


def _normalize_target(raw: Any) -> Optional[Any]:
    """Return a deterministic str / list-of-str / None target, or raise."""
    if raw is None:
        return None
    if isinstance(raw, str):
        text = raw.strip()
        return text or None
    if isinstance(raw, list):
        items: List[str] = []
        for item in raw:
            if not isinstance(item, str):
                raise ValueError("target list must contain only strings")
            text = item.strip()
            if text:
                items.append(text)
        return items
    raise ValueError("target must be a string or a list of strings")


def _cli_path() -> Path:
    return PROJECT_ROOT / CLI_REL_PATH


def _build_argv(action: str, target: Optional[Any], cli_path: Path) -> List[str]:
    argv: List[str] = [sys.executable, str(cli_path), action]
    if isinstance(target, str):
        argv.append(target)
    elif isinstance(target, list):
        argv.extend(target)
    argv.append("--json")
    return argv


def _error_result(code: str, detail: str) -> Dict[str, Any]:
    return {"error": code, "detail": detail}


def _parse_stdout(stdout: str) -> Optional[Dict[str, Any]]:
    text = stdout.strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    return parsed


def _verdict_passed(exit_code: int, result: Dict[str, Any]) -> bool:
    if exit_code != 0:
        return False
    if "error" in result:
        return False
    reported = result.get("passed")
    if isinstance(reported, bool):
        return reported
    return True


def _run_cli(argv: List[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        argv,
        capture_output=True,
        text=True,
        cwd=str(PROJECT_ROOT),
        timeout=CLI_TIMEOUT_SECONDS,
    )


def evaluate(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Validate the request, shell out to the Lab CLI, normalize the verdict."""
    action_raw = payload.get("action")
    action = DEFAULT_ACTION if action_raw is None else str(action_raw).strip()
    if action not in VALID_ACTIONS:
        return {
            "action": action,
            "target": payload.get("target"),
            "passed": False,
            "exit_code": EXIT_INVALID_REQUEST,
            "result": _error_result(
                "invalid_action",
                "action must be one of " + ", ".join(VALID_ACTIONS),
            ),
        }

    try:
        target = _normalize_target(payload.get("target"))
    except ValueError as exc:
        return {
            "action": action,
            "target": payload.get("target"),
            "passed": False,
            "exit_code": EXIT_INVALID_REQUEST,
            "result": _error_result("invalid_target", str(exc)),
        }

    if action == "certify" and not target:
        return {
            "action": action,
            "target": target,
            "passed": False,
            "exit_code": EXIT_INVALID_REQUEST,
            "result": _error_result(
                "invalid_target", "certify requires a mechanism id or path"
            ),
        }

    cli_path = _cli_path()
    if not cli_path.is_file():
        return {
            "action": action,
            "target": target,
            "passed": False,
            "exit_code": EXIT_CLI_MISSING,
            "result": _error_result(
                "cli_missing", f"expected Lab CLI at {CLI_REL_PATH}"
            ),
        }

    argv = _build_argv(action, target, cli_path)

    try:
        proc = _run_cli(argv)
    except subprocess.TimeoutExpired:
        return {
            "action": action,
            "target": target,
            "passed": False,
            "exit_code": EXIT_TIMEOUT,
            "result": _error_result(
                "timeout", f"Lab CLI exceeded {CLI_TIMEOUT_SECONDS}s"
            ),
        }
    except OSError as exc:
        return {
            "action": action,
            "target": target,
            "passed": False,
            "exit_code": EXIT_CLI_MISSING,
            "result": _error_result("subprocess_error", str(exc)),
        }

    exit_code = int(proc.returncode)
    parsed = _parse_stdout(proc.stdout)
    if parsed is None:
        detail = proc.stderr.strip() or proc.stdout.strip() or "no CLI output"
        return {
            "action": action,
            "target": target,
            "passed": False,
            "exit_code": exit_code,
            # Python reports the underlying import error at the end of a traceback.
            "result": _error_result("invalid_json", detail[-500:]),
        }

    return {
        "action": action,
        "target": target,
        "passed": _verdict_passed(exit_code, parsed),
        "exit_code": exit_code,
        "result": parsed,
    }


def _write_json(path: Path, obj: Dict[str, Any]) -> None:
    if not GuardedWriter:
        raise RuntimeError("GuardedWriter not available")
    writer = GuardedWriter(
        PROJECT_ROOT,
        tmp_roots=["LAW/CONTRACTS/_runs/_tmp"],
        durable_roots=["LAW/CONTRACTS/_runs", "CAPABILITY/SKILLS"],
    )
    writer.open_commit_gate()
    rel_path = path.resolve().relative_to(PROJECT_ROOT)
    writer.mkdir_auto(str(rel_path.parent))
    writer.write_auto(str(rel_path), json.dumps(obj, indent=2, sort_keys=True))


def main(argv: List[str]) -> int:
    if len(argv) != 3:
        sys.stderr.write("Usage: run.py <input.json> <output.json>\n")
        return 2

    input_path = Path(argv[1])
    output_path = Path(argv[2])

    if not ensure_canon_compat(Path(__file__).resolve().parent):
        return 1

    try:
        payload = _load_json(input_path)
    except (OSError, ValueError) as exc:
        print(f"Error reading input: {exc}")
        return 1

    result = evaluate(payload)

    try:
        _write_json(output_path, result)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Error writing output: {exc}")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
