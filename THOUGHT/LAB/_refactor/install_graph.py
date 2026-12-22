"""Install the local CLI, agent routing skill and user units for the prepared private engines."""
import argparse
import hashlib
import os
from pathlib import Path
import shlex
import subprocess

HERE = Path(__file__).resolve().parent
HOME = Path.home()
BASE = HOME / ".local/share/ags-graph"
UNITS = HOME / ".config/systemd/user"
BIN = HOME / ".local/bin/ags-graph"
SKILL = "ags-knowledge-graph"
OWNER = "# Managed by AGS live graph v1"
# Only the interactive clients read the message board. Pin the complete background import set.
WORKERS = ("live_graph", "graph_search", "call_overlay", "repo_graph", "impact", "connections", "audio_refs", "evidence_links")
SERVICES = ("ags-graph.service", "ags-graph-index@.service")
TIMERS = [f"ags-graph-index@{name}.timer" for name in ("semantic", "docs", "calls")]


PAGE = "ags-graph-vault.service"
TRIGGER = "ags-graph-vault.path"


def runner_check(workers=WORKERS):
    hashes = {}
    for name in workers:
        file = HERE / f"{name}.py"
        if file.resolve(strict=True) != file:
            raise ValueError(f"Linked worker {file}")
        hashes[str(file)] = hashlib.sha256(file.read_bytes()).hexdigest()
    return f"""{OWNER}
import hashlib
from pathlib import Path
for file, expected in {hashes!r}.items():
    p = Path(file)
    if p.resolve(strict=True) != p or hashlib.sha256(p.read_bytes()).hexdigest() != expected:
        raise SystemExit("Review changes before renewing AGS worker pins: " + file)
"""


def service(indexer=False):
    cmd = f'"{HERE}/graph_search.py" update %i' if indexer else f'"{HERE}/live_graph.py"'
    suffix = "TimeoutStartSec=35min" if indexer else """Restart=always
RestartSec=60s

[Install]
WantedBy=default.target"""
    return f"""{OWNER}
[Unit]
Description=AGS {'offline %i index' if indexer else 'whole repository knowledge graph'}
StartLimitIntervalSec=0

[Service]
Type={'oneshot' if indexer else 'simple'}
Nice=12
IOSchedulingClass=idle
UMask=0077
NoNewPrivileges=yes
Environment=PATH=/usr/bin:/bin OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 GIT_OPTIONAL_LOCKS=0
Environment="XDG_CACHE_HOME={BASE}/state/cache" "TMPDIR={BASE}/state/cache"
ExecStartPre=/usr/bin/python3 -IB "{BASE}/tools/check.py"
ExecStart=/usr/bin/python3 -IB {cmd}
{suffix}
"""


def timer(name):
    wait = "10min" if "calls" in name else "2min"
    return f"""{OWNER}
[Unit]
Description=Refresh AGS %i when the repository changes

[Timer]
OnActiveSec={'4min' if 'calls' in name else '30s'}
OnUnitInactiveSec={wait}
AccuracySec=10s

[Install]
WantedBy=timers.target
"""


def vault_service():
    return f"""{OWNER}
[Unit]
Description=Refresh the generated CAT_CAS results page from committed AGS reports

[Service]
Type=oneshot
Nice=12
IOSchedulingClass=idle
NoNewPrivileges=yes
UMask=0077
Environment=PATH=/usr/bin:/bin GIT_OPTIONAL_LOCKS=0
Environment="TMPDIR={BASE}/state/cache"
ExecStartPre=/usr/bin/python3 -IB "{BASE}/tools/check_report.py"
ExecStart=/usr/bin/python3 -IB "{HERE}/vault_results.py" --refresh-existing
"""


def vault_path():
    return f"""{OWNER}
[Unit]
Description=Watch AGS main for new Lab evidence

[Path]
PathChanged={HERE.parents[2]}/.git/refs/heads/main
Unit={PAGE}

[Install]
WantedBy=default.target
"""


def files():
    skill = (HERE / SKILL / "SKILL.md").read_text().rstrip()
    return {
        BIN: f"#!/bin/sh\n{OWNER}\numask 077\nexec /usr/bin/python3 -IB {shlex.quote(str(HERE / 'ags_graph.py'))} \"$@\"\n",
        HOME / ".agents/skills" / SKILL / "SKILL.md": f"{skill}\n\n<!-- {OWNER} -->\n",
        BASE / "tools/check.py": runner_check(),
        BASE / "tools/check_report.py": runner_check(("vault_source", "vault_results")),
        UNITS / PAGE: vault_service(),
        UNITS / TRIGGER: vault_path(),
        UNITS / SERVICES[0]: service(),
        UNITS / SERVICES[1]: service(True),
        **{UNITS / name: timer(name) for name in TIMERS},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--renew", action="store_true", help="Repin reviewed code and refresh managed settings")
    args = parser.parse_args()
    os.umask(0o077)
    if (HERE.parent / ".agent-root").read_text().strip() != "ags-lab-root-v1":
        raise SystemExit("Wrong Lab")
    root = subprocess.check_output(["git", "-C", str(HERE), "rev-parse", "--show-toplevel"], text=True).strip()
    if str(HERE) != root + "/THOUGHT/LAB/_refactor":
        raise SystemExit("Wrong repository")
    for dep in ("tools/codebase-memory-mcp", "tools/xerj", "tools/sem_packages/semble",
                "models/minilm", "models/blink-code-16M-int8", "models/shimmer", "state", "cbm", "sem", "docs"):
        if not (BASE / dep).exists():
            raise SystemExit(f"Missing local engine dependency {dep}")
    payload = files()
    for path in payload:
        if path.resolve() != path or path.is_symlink():
            raise SystemExit(f"Refusing linked target {path}")
        if path.exists() and (not args.renew or OWNER not in path.read_text()):
            raise SystemExit(f"Refusing to overwrite {path}")
    (BASE / "state/cache").mkdir(exist_ok=True)
    for path, data in payload.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w" if args.renew else "x") as output:
            output.write(data)
        path.chmod(0o700 if path == BIN else 0o600)
    units = (*SERVICES, *TIMERS, PAGE, TRIGGER)
    subprocess.run(["systemd-analyze", "--user", "verify", *[str(UNITS / f) for f in units]],
                   check=True)
    ctl = ["systemctl", "--user"]
    subprocess.run(ctl + ["daemon-reload"], check=True)
    enabled = [SERVICES[0], *TIMERS, TRIGGER]
    subprocess.run(ctl + ["enable", *enabled], check=True)
    subprocess.run(ctl + ["restart" if args.renew else "start", *enabled], check=True)
    subprocess.run(ctl + ["start", PAGE], check=True)
    print("Installed", BIN, "and", SKILL)


if __name__ == "__main__":
    main()
