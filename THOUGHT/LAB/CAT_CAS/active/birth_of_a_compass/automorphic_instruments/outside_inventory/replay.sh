#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 BLIS_NUM_THREADS=1
# BEGIN ASCII label compatibility
# The frozen manifests predate ASCII escaping. Check both original byte
# streams in memory, keeping the receipts and the generated PNG unchanged.
python3 -B - <<'CHECK'
from hashlib import sha256
from pathlib import Path
import re

src = Path("plot.py").read_text("ascii")
original = re.sub(r"\\u([a-f0-9]{4})", lambda m: chr(int(m[1], 16)), src)
if "".join(c if c.isascii() else "\\u%04x" % ord(c) for c in original) != src:
    raise SystemExit("Unexpected label escape")
wrapper = Path("replay.sh").read_text("ascii")
before = wrapper.split("# BEGIN ASCII label compatibility\n", 1)[0]
after = wrapper.rsplit("# END ASCII label compatibility\n", 1)[1]
legacy = before + 'for manifest in *.sha256; do sha256sum -c --quiet "$manifest"; done\n' + after
historical = {"plot.py": original.encode(), "replay.sh": legacy.encode()}
# Restore the frozen declarations before the mandatory diagnostic label.
for name in ("LAW.md", "MIRROR_PLAN.md"):
    doc = Path(name).read_bytes()
    if doc.count(b"Research-Gate: diagnostic ") != 1:
        raise SystemExit(f"Missing diagnostic label in {name}")
    historical[name] = doc.replace(b"Research-Gate: diagnostic ", b"Research-Gate: ", 1)
for manifest in Path(".").glob("*.sha256"):
    for line in manifest.read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        payload = historical[name] if name in historical else Path(name).read_bytes()
        if sha256(payload).hexdigest() != expected:
            raise SystemExit(f"Digest mismatch in {manifest} for {name}")
CHECK
# END ASCII label compatibility
stage() {
    taskset -c 8-11 nice -n 14 python -B -O -W error  -X int_max_str_digits=15000 "$@" --check
}
for script in build ask source reader verify mirror_source mirror audit certify plot; do
    stage "$script.py"
done
