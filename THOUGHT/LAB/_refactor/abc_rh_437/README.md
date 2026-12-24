# Replaying the external abc and RH proofs

Read [the research report](Arithmetic_geometry_and_catalysis.md) for the mathematical scope and [the receipt](receipt.json) for the proof roots, axiom reports, rejected controls, dependency paths and independent check.

The input is [Sernau’s edition](https://github.com/lsernau/abc-lean/tree/6b1a33c1a32933e35fb9584b09ac00f74f4eea16), a rewrite of the Alpöge et al. release. Its project pins Lean and Mathlib 4.36.0. This replay targets the union of the imports of `Theorems.Abc` and `Theorems.Riemann` using Lean and Mathlib 4.37.1. Every external project module in that union is built from source. The supporting Mathlib libraries use their published binary cache. The independent check includes dependencies reached from the exported proof roots, including used Mathlib declarations.

## Reproduction

Use Linux x86-64 with the official Lean 4.37.1 release on PATH, including Lake, leanexport and con-ron. Use the Lab Python environment with Python 3.12+, curl and Bubblewrap with working unprivileged user namespaces. Allow roughly 16 GiB free for archives, packages and outputs. Use two fresh, separate, empty, managed disk-backed payloads for BUILD and LOGS. Use the Lab root as the current directory.

```sh
set -eu
: "${BUILD:?}" "${LOGS:?}"
export TMPDIR="$BUILD"
audit=_refactor/abc_rh_437
python3 -B "$audit/prepare.py" "$BUILD"
python3 -B "$audit/verify.py" "$BUILD/external/src" "$BUILD" "$LOGS" 12
python3 -B "$audit/compare.py" "$LOGS/receipt.json"
```

To use an existing source archive, seed BUILD with the matching `abc.tgz` before preparation. An already unpacked matching source directory can replace the first argument to verify.py. Preparation pins the [archive digests](archives.json) and [dependency revisions](dependencies.json). A changed archive requires review even if only the compression has changed. Do not use a shared package directory for this replay.

1. [rebuild.py](rebuild.py) checks the [649 original input digests](inputs.json), applies the unique literal edits in [ports.json](ports.json) to individual read-only source overlays, and computes the import closure. Original sources stay intact. Only the compiler output directory is writable by the build inside the isolated environment. The compiler has no network access. Use a fresh payload to reproduce a full build. Within one run, retries reuse an object only when its digest, source, flags, compiler and transitive dependency keys match. Never reuse the journal across dependency installations.
2. [Locked.lean](Locked.lean) states the targets with Mathlib alone. [Verify.lean](Verify.lean) applies the external results and reports the axioms for each root. [verify.py](verify.py) checks these reports with the Lab’s FormalGen checker. The two deliberately incorrect applications must produce the expected type mismatches. [Compass.lean](Compass.lean) is a separate elementary check.
3. [Trace.lean](Trace.lean) searches dependencies of elaborated proof values, including opaque theorem bodies. A path establishes use in this proof. It does not establish logical necessity.
4. The exporter writes the union of the named proof dependencies to a regular file in BUILD. Con-ron checks a read-only binding of that file in verified mode. Both processes must finish successfully. [The stream audit](stream_audit.py) resolves names in the export, requires all 16 roots to occur as theorems and checks its axiom declarations. The receipt records the byte count and SHA-256 of that exact stream. The comparison ignores elapsed time only. A digest difference calls for review even if another ordering would express equivalent proofs.

The [upstream license](LICENSE.upstream), [notice](NOTICE.upstream) and [attribution](https://github.com/lsernau/abc-lean/blob/6b1a33c1a32933e35fb9584b09ac00f74f4eea16/ATTRIBUTION.md) apply to the external material. The compatibility edits, wrappers and replay scripts are Lab work.
