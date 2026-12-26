#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 BLIS_NUM_THREADS=1
# BEGIN panel record compatibility
# Verify the byte-exact historical records before replaying the object schema.
python3 -B - <<'CHECK'
from pathlib import Path
from hashlib import sha256
import json

here = Path.cwd()
panel = here.parent / "picard_compass"
wrapper = Path("replay.sh").read_text("ascii")
before = wrapper.split("# BEGIN panel record compatibility\n", 1)[0]
after = wrapper.rsplit("# END panel record compatibility\n", 1)[1]
legacy = before + 'for manifest in *.sha256; do sha256sum -c --quiet "$manifest"; done\n' + after
judge = (panel / "check.py").read_text("ascii")
old = judge.split("    # BEGIN panel envelope\n", 1)[0] + '    save("results",out)\n'
historical = {here / "replay.sh": legacy.encode(), panel / "check.py": old.encode()}
for manifest in Path(".").glob("*.sha256"):
    for line in manifest.read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        path = Path(name).resolve()
        payload = historical[path] if path in historical else path.read_bytes()
        if sha256(payload).hexdigest() != expected:
            raise SystemExit(f"Digest mismatch in {manifest} for {name}")
CHECK
# END panel record compatibility
(cd ../picard_faces; sha256sum -c --quiet test.sha256)
stage() {
    taskset -c 8-11 nice -n 14 python -B -O -W error "$@" --check
}
stage acquire.py train
stage scramble.py
stage read_clock.py
stage acquire.py test
stage dual.py
stage grade.py
# Numerical LP proposals are archived inputs. Recheck every claim with Arb.
stage adversary.py
stage separate.py
stage certify.py
stage plot.py
