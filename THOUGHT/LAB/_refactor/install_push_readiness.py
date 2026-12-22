"""Install or renew the local, offline Lab preflight timer after reviewing its inputs."""
import hashlib
from pathlib import Path
import subprocess
import sys

LAB = Path(__file__).resolve().parents[1]
ROOT = LAB.parents[1]
WORKER = LAB / "_refactor/push_readiness.py"
STATE = Path.home() / ".local/state/ags-push-readiness"
UNITS = Path.home() / ".config/systemd/user"
NAME = "ags-push-readiness"
OWNER = "# Managed by AGS Lab push readiness"
INPUTS = (WORKER, Path(__file__).resolve(), *(ROOT / p for p in (
    ".githooks/pre-commit", ".githooks/pre-push", "CAPABILITY/__init__.py",
    "CAPABILITY/TOOLS/__init__.py", "CAPABILITY/TOOLS/utilities/__init__.py",
    "CAPABILITY/TOOLS/utilities/pre_push_guard.py", "CAPABILITY/TOOLS/utilities/snapshot_push.py",
    "CAPABILITY/TOOLS/utilities/lab_scope.py", "CAPABILITY/TOOLS/utilities/lab_checks.py",
)))


def units():
    return {
        "service": f"""{OWNER}
[Unit]
Description=Check outgoing AGS Lab commits locally
ConditionPathExists={LAB}/.agent-root

[Service]
Type=oneshot
Nice=12
IOSchedulingClass=idle
NoNewPrivileges=yes
RestrictAddressFamilies=AF_UNIX
UMask=0077
Environment=PATH=/usr/bin:/bin
WorkingDirectory={ROOT}
ExecStartPre=/usr/bin/sha256sum --check --status "{STATE}/inputs.sha256"
ExecStart=/usr/bin/python3 -IBS "{WORKER}"
""",
        "timer": f"""{OWNER}
[Unit]
Description=Recheck local AGS push readiness

[Timer]
OnStartupSec=2min
OnUnitInactiveSec=2min

[Install]
WantedBy=timers.target
"""}


def install():
    paths = {UNITS / f"{NAME}.{suffix}": text for suffix, text in units().items()}
    for path in paths:
        if path.is_symlink() or (path.exists() and not path.read_text().startswith(OWNER + "\n")):
            raise ValueError(f"Unmanaged unit {path}")
    pins = []
    for path in INPUTS:
        if path.resolve(strict=True) != path:
            raise ValueError(f"Linked input {path}")
        blob = subprocess.check_output(["git", "show", "HEAD:" + str(path.relative_to(ROOT))], cwd=ROOT)
        if blob != path.read_bytes():
            raise ValueError(f"Commit or review changed input {path}")
        pins.append(f"{hashlib.sha256(blob).hexdigest()}  {path}\n")
    STATE.mkdir(mode=0o700, parents=True, exist_ok=True)
    sums = STATE / "inputs.sha256"
    if STATE.resolve() != STATE or sums.is_symlink():
        raise ValueError("Linked state directory or pin file")
    sums.write_text("".join(pins))
    for path, text in paths.items():
        path.write_text(text)
    subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)
    subprocess.run(["systemctl", "--user", "enable", "--now", NAME + ".timer"], check=True)
    subprocess.run(["systemctl", "--user", "start", NAME + ".service"], check=True)


if __name__ == "__main__":
    if sys.argv[1:] != ["--install"]:
        sys.exit("Use --install after reviewing the pinned worker and governance files")
    install()
