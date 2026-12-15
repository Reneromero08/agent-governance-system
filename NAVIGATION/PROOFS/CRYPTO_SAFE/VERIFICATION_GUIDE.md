# Release verification

A release seal answers two questions. Who signed the manifest, and does this Git checkout match what they signed? The [tag workflow](../../../.github/workflows/release-seal.yml) requires both a valid signature and the complete tracked inventory for new version tags.

## Quick verification

Run from the root of the Git checkout at the tag you intend to check. Install [the runtime dependencies](../../../requirements.txt) first. Compare the public key against a copy you trust independently. A key shipped alongside a manifest cannot establish the publisher's identity by itself.

```sh
VERSION=$(git describe --tags --exact-match HEAD)
python -m CAPABILITY.TOOLS.catalytic.verify_release \
  --repo-dir . --version "$VERSION" --require-complete \
  --pubkey LAW/CONTRACTS/_keys/release.pub --json
```

Use the intended tag explicitly if several tags point to the same commit. The CLI takes a version directory name. It does not switch revisions. An untagged development checkout may have no matching seal. A source ZIP lacks the Git index required for complete verification.

## Check a tag from another revision

To inspect a tag without switching checkouts, set `VERSION` to its name and use its full object ID. This is how the [pre-push hook](../../../.githooks/pre-push) checks each outgoing `v*` tag. Git supplies the object ID and the destination tag name directly to the hook.

```sh
OID=$(git rev-parse --verify "refs/tags/$VERSION") &&
python -m CAPABILITY.TOOLS.catalytic.verify_release \
  --repo-dir . --version "$VERSION" --git-object "$OID" --require-complete \
  --pubkey LAW/CONTRACTS/_keys/release.pub --json
```

The verifier follows annotated tags to their commit and reads the manifest, signature and tracked contents from that commit. Local edits and staged files do not affect this comparison. Object verification always requires a trusted public key and a complete format 2 seal matching the destination version. The receipt guard checks the same outgoing commit.

The command should exit with code `0` and report `"passed": true`. Code `1` means verification failed. Code `2` indicates a command or file error. Resolve a failure before releasing. Keep the original signature and manifest intact.

## What verification checks

The [sealer](../../../CAPABILITY/PRIMITIVES/release_sealer.py) stores `RELEASE_MANIFEST.json` and `RELEASE_MANIFEST.json.sig` in `NAVIGATION/PROOFS/RELEASES/<version>/`. The Ed25519 signature covers the manifest, including its SHA-256 content hashes, Git modes and exclusions.

| Entry | What format 2 checks |
| --- | --- |
| Regular file | The normalized Git blob, size, indexed mode and local content. Unicode and whitespace in filenames are preserved. |
| Symbolic link | The stored target bytes. A target may be a directory or be absent. The verifier does not traverse the link. |
| Submodule | The commit ID recorded by the superproject. Verify the submodule contents separately. |
| Inventory | Missing and unexpected tracked entries both fail. Only this version's own manifest and signature are automatically omitted. Earlier seals are included. |

The strict check rejects legacy seals and custom prefix exclusions. A scoped seal can be inspected without `--require-complete`. Its declared prefixes narrow what it covers. Untracked files, ignored files, external archives and the scientific validity of experiments are outside a Git inventory check. Archive receipts and research replays have their own checks.

## Creating a sealed release

1. Review the public payload, exact commit and staged state. Finish the code and documentation first. Record the candidate revision. Choose a new version name and supply an authorized private key kept outside the repository.
2. Set `VERSION` and `SIGNING_KEY` in your shell, then run the commands below. Release signing is a separate publisher action.

```sh
python -m CAPABILITY.TOOLS.catalytic.seal_release seal \
  --repo-dir . --version "$VERSION" --private-key "$SIGNING_KEY"
python -m CAPABILITY.TOOLS.catalytic.verify_release \
  --repo-dir . --version "$VERSION" --require-complete \
  --pubkey LAW/CONTRACTS/_keys/release.pub
```

3. Review the two generated files. The manifest records the source commit before the seal is added. Commit only the reviewed seal through the usual process. Verify again at the exact release candidate. Any other tracked change calls for a fresh review and seal.
4. Run the [local gate](../../../CAPABILITY/TOOLS/utilities/ci_local_gate.py) for that candidate and remote base. Check the resulting CI before publication. A valid seal cannot replace a push receipt or passing tests.

## Understanding results

- `EXTRA_FILE` or `MISSING_FILE` — Compare the named path with the index, the checkout and the release manifest.
- `TAMPERED_FILE` — Inspect bytes, normalization, Git mode, link target and submodule ID. A working edit or a mismatched revision can also cause this result.
- `INVALID_SIGNATURE` — Check the trusted public key and the exact signed bytes. Editing historical paths breaks the signature.
- `MANIFEST_CORRUPTED` — Inspect the format, computed hashes and scope. Strict mode rejects a valid but partial seal.
- `MANIFEST_NOT_FOUND` or `SIGNATURE_NOT_FOUND` — Check the version directory and the selected revision.

## Historical v3.9.0 record

The [original manifest](../RELEASES/v3.9.0/RELEASE_MANIFEST.json) has 4,080 entries. Its signature verifies against the repository public key. A later directory refactor at `95c746d67` rewrote 167 names inside the signed JSON. The repair restores the original tag bytes, including the historical names.

The signed inventory and the tag tree differ. Eight tracked entries besides the seal pair are absent from the manifest. One signed checkpoint path has a repeated directory prefix and is absent from the tag. The legacy verifier checks listed files only and can report differences. Do not treat this historical signature as proof of complete coverage or use it to verify today's branch.
