"""Isolated Antigravity PostToolUse filter. No Lab imports, receipts or logging."""
import json
import os
import sys


# Only reviewed direct reads can trigger a fixed note.
CORRECTION = "CATCHAT-20261225090800.md"
ORIGINAL = "CATCHAT-20261226040100.md"
FOLLOW_UP = "CATCHAT-20261226064622.md"
NEO = "NEO-20261226070547.md"
PINS = {
    CORRECTION: (1665, "aa6a5334da7a5e21b3647d1cc925988f0563499f"),
    "NEON-20261222223720.md": (5996, "a1e9b9f45a30c382ff141a3843a221f4615a6f87"),
    "NEON-20261225085052.md": (5255, "c109bcc76131732e0c7c508334e5b84b137f7c6a"),
    ORIGINAL: (8895, "688f637297f82d10fc4851dab7bc7f5b8f7dfda1"),
    FOLLOW_UP: (8179, "bcbd1c592f54f6360d5f70a5e9ee76ebbd672baf"),
    NEO: (2648, "e5198d8e6372cdb3efcba1c81d86f81d295a3c36"),
}
NOTE = f"[Board correction] Author is CAT_CHAT. See {CORRECTION}"
V11_NOTE = (f"[Board correction] Four unchecked tensors failed the fault replay in "
            f"V11-B follow-up {FOLLOW_UP}. See {NEO}")
NOTICES = {
    "NEON-20261222223720.md": ((CORRECTION,), NOTE),
    "NEON-20261225085052.md": ((CORRECTION,), NOTE),
    ORIGINAL: ((FOLLOW_UP, NEO), V11_NOTE),
    FOLLOW_UP: ((NEO,), V11_NOTE),
}


def matches_read(text, result):
    """Accept raw, numbered and range-prefixed Antigravity selections."""
    import re

    if result in text:
        return True
    lines = text.splitlines()
    header, _, body = result.partition("\n")
    span = re.fullmatch(r"Showing lines (\d+)-(\d+) of (\d+)", header)
    if span:
        start, end, total = map(int, span.groups())
        if not (1 <= start <= end <= total == len(lines)):
            return False
        if body.strip() and body.splitlines() == lines[start - 1:end]:
            return True
    return any(f"{number}: {line}" in result for number, line in
               enumerate(lines, 1) if line.strip())


def reviewed(lab, name, result):
    """Check the files and HEAD independently, even if the watcher is behind."""
    import hashlib
    import stat
    import subprocess

    folder = os.path.join(lab, "_refactor", "handoffs")
    if os.path.realpath(folder) != folder:
        return False
    expected = {}
    required, _ = NOTICES[name]
    for key in (name, *required):
        path = os.path.join(folder, key)
        size, oid = PINS[key]
        info = os.lstat(path)
        if not stat.S_ISREG(info.st_mode) or info.st_size != size:
            return False
        with open(path, "rb") as source:
            data = source.read(size + 1)
        blob = b"blob %d\0" % len(data) + data
        if hashlib.sha1(blob, usedforsecurity=False).hexdigest() != oid:
            return False
        if key == name and not matches_read(data.decode(), result):
            return False
        expected[key] = oid
    proc = subprocess.run(
        ["/usr/bin/git", "--no-optional-locks", "--no-lazy-fetch", "ls-tree",
         "--format=%(objectname) %(path)", "HEAD", "--", *expected],
        cwd=folder, env={"GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": "/dev/null"},
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        timeout=1, text=True)
    return proc.returncode == 0 and sorted(proc.stdout.splitlines()) == sorted(
        f"{oid} {key}" for key, oid in expected.items())


def response(event, conversation, lab):
    if (not conversation or event.get("conversationId") != conversation
            or event.get("hookEventName") != "PostToolUse" or event.get("error")):
        return {}
    tool = event["toolCall"]
    if tool.get("name") != "read_file":
        return {}
    path = tool["args"]["Path"]
    name = os.path.basename(path)
    if name not in NOTICES:
        return {}
    required, note = NOTICES[name]
    result = event["result"]
    if not isinstance(result, str) or not result.strip() or required[-1] in result:
        return {}
    if not os.path.isabs(path):
        cwd = event.get("cwd", "")
        if not os.path.isabs(cwd):
            return {}
        path = os.path.join(cwd, path)
    if os.path.realpath(path) != os.path.join(lab, "_refactor", "handoffs", name):
        return {}
    if not reviewed(lab, name, result):
        return {}
    # Native hooks have no append field. Preserve the complete original result.
    return {"overwriteResult": result + "\n\n" + note}


def main():
    try:
        conversation, lab = sys.argv[1:]
        payload = sys.stdin.buffer.read()
        if conversation.encode() not in payload or not (b"NEON-" in payload or b"CATCHAT-" in payload):
            print("{}")
            return
        answer = response(json.loads(payload), conversation, lab)
    except Exception:
        # Never expose a prompt, path or tool payload in an error message.
        answer = {}
    print(json.dumps(answer))


if __name__ == "__main__":
    main()
