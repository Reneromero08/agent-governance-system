"""Single-use JSON contract for the AGS stdio server. No prompts or CLI argument parsing."""
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

if __package__:
    from . import board_api
else:
    # The parent uses python -IB, which excludes PYTHONPATH and the script directory.
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from _refactor import board_api


def respond(request):
    handlers = {"checkpoint": board_api.checkpoint, "discover": board_api.discover,
                "evidence": board_api.evidence, "tasks": board_api.tasks}
    if (not isinstance(request, dict) or set(request) != {"operation", "arguments"}
            or not isinstance(request["operation"], str) or request["operation"] not in handlers
            or not isinstance(request["arguments"], dict)):
        return {"error": "Invalid board operation or arguments"}
    try:
        return {"result": handlers[request["operation"]](**request["arguments"])}
    except ValueError as exc:
        return {"error": str(exc)}
    except (OSError, ImportError, sqlite3.Error, subprocess.SubprocessError):
        return {"error": "Board data or required local runtime unavailable"}
    except TypeError:
        return {"error": "Invalid arguments for this board operation"}


def handle_input(data):
    try:
        request = json.loads(data)
    except (ValueError, UnicodeError):
        return {"error": "Expected a single JSON request"}
    if board_api.board.markdown_mode():
        operation = request.get("operation") if isinstance(request, dict) else None
        args = request.get("arguments") if isinstance(request, dict) else None
        action = args.get("action") if operation == "tasks" and isinstance(args, dict) else None
        if (operation == "checkpoint" or action == "take") and not os.environ.get("AGS_AGENT_ID"):
            return {"error": "Personal operations require a registered AGS_AGENT_ID. " + board_api.board.PAUSED}
        if action not in ("extend", "drop"):
            return {"error": board_api.board.PAUSED}
    return respond(request)


if __name__ == "__main__":
    response = handle_input(sys.stdin.buffer.read())
    sys.stdout.buffer.write(json.dumps(response, allow_nan=False, separators=(",", ":")).encode() + b"\n")
