"""Single-use JSON contract for the AGS stdio server. No prompts or CLI argument parsing."""
import json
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


if __name__ == "__main__":
    try:
        response = respond(json.loads(sys.stdin.buffer.read()))
    except (ValueError, UnicodeError):
        response = {"error": "Expected a single JSON request"}
    sys.stdout.buffer.write(json.dumps(response, allow_nan=False, separators=(",", ":")).encode() + b"\n")
