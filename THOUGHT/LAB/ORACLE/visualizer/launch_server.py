"""Cross-platform detached server launcher for ORACLE visualizer."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAB_ROOT = HERE.parents[1]
if str(LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(LAB_ROOT))

try:
    from _lib.env_paths import python_exe
    PY_EXE = python_exe()
except ImportError:
    PY_EXE = sys.executable

SERVER_PY = HERE / "server.py"
LOG = HERE / "server.log"
ERR = HERE / "server.err"


def launch() -> int:
    with LOG.open("ab") as log_f, ERR.open("ab") as err_f:
        kwargs: dict[str, object] = {
            "stdout": log_f,
            "stderr": err_f,
            "stdin": subprocess.DEVNULL,
            "cwd": str(HERE),
            "close_fds": True,
        }
        if os.name == "nt":
            kwargs["creationflags"] = 0x00000008 | 0x00000200
        else:
            kwargs["start_new_session"] = True
        p = subprocess.Popen([PY_EXE, "-u", str(SERVER_PY)], **kwargs)
    print(f"server pid: {p.pid}")
    return p.pid


if __name__ == "__main__":
    launch()
