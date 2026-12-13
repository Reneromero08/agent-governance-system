"""Back up the Shizzle vault with protected files excluded to a dedicated private GitHub repository."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import sys

if __package__:
    from .shizzle_source import collect, folders
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from shizzle_source import collect, folders


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def fingerprint(blobs):
    return hashlib.sha256(json.dumps(blobs, sort_keys=True).encode()).hexdigest()


class Backup:
    def __init__(self, owner, name, repo_id):
        self.owner, self.name, self.repo_id = owner, name, repo_id
        self.repo = owner + "/" + name

    def api(self, route, payload=None, method="POST"):
        args = ["/usr/bin/gh", "api", "--hostname", "github.com", route]
        body = None
        if payload is not None:
            args.extend(["--method", method, "--input", "-"])
            body = json.dumps(payload, ensure_ascii=False).encode()
        result = subprocess.run(args, input=body, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                timeout=90)
        if result.returncode:
            # Do not echo request contents, notes, or credential diagnostics.
            error = result.stderr.decode(errors="replace")
            code = next((x[:3] for x in error.split() if x[:3].isdigit()), "unknown")
            raise RuntimeError(f"GitHub request failed: {route} ({code})")
        return json.loads(result.stdout)

    def target(self):
        require(self.api("user")["login"] == self.owner, "Unexpected GitHub account")
        info = self.api("repos/" + self.repo)
        require(info["id"] == self.repo_id and info["full_name"] == self.repo
                and info["private"] is True and info["visibility"] == "private"
                and info["default_branch"] == "main" and not info["fork"] and not info["archived"]
                and info["permissions"]["admin"], "Private destination check failed")
        return info

    def tip(self):
        url = "repos/" + self.repo + "/git/"
        head = self.api(url + "ref/heads/main")["object"]["sha"]
        commit = self.api(url + "commits/" + head)
        tree = commit["tree"]["sha"]
        blobs = self.tree(tree)
        require(commit["message"] == self.message(blobs), "Remote edited outside this backup")
        return head, tree, blobs

    def tree(self, tree):
        items = self.api("repos/" + self.repo + "/git/trees/" + tree + "?recursive=1")
        require(not items["truncated"] and items["sha"] == tree, "Incomplete remote tree")
        blobs = {x["path"]: x["sha"] for x in items["tree"] if x["type"] == "blob"}
        require(all(x["mode"] in ("040000", "100644") for x in items["tree"]), "Non-note object")
        return blobs

    @staticmethod
    def message(blobs):
        prefix = "Shizzle Vault" if "VAULT_MAP.md" in blobs else "CAT_CAS vault"
        return prefix + " snapshot " + fingerprint(blobs)

    def upload(self, base, tree, notes, changes, known):
        """Post Git objects only. Publish a single commit after the full tree matches."""
        items = []
        size = 0
        uploaded = 0

        def batch(parent):
            self.target()
            payload = {"tree": items}
            if parent:
                payload["base_tree"] = parent
            return self.api(base+"trees", payload)["sha"]

        for p in changes:
            data, blob = notes[p].data, notes[p].blob
            item = dict(path=p, mode="100644", type="blob")
            if blob in known:
                item["sha"] = blob
            else:
                try:
                    if b"\x00" in data:
                        raise ValueError("binary")
                    item["content"] = data.decode("utf-8")
                    size += len(data)
                except ValueError:
                    if uploaded % 8 == 0:
                        self.target()
                    encoded = base64.b64encode(data).decode("ascii")
                    result = self.api(base+"blobs", {"content": encoded, "encoding": "base64"})
                    require(result["sha"] == blob, "Binary blob mismatch")
                    item["sha"] = blob
                    known.add(blob)
                    uploaded += 1
                    if uploaded % 10 == 0:
                        print("Verified binary blobs:", uploaded, flush=True)
            items.append(item)
            if size >= 3000000:
                tree, items, size = batch(tree), [], 0
        return batch(tree) if items else tree

    def sync(self, notes, migrate=False):
        desired = {p: n.blob for p, n in notes.items()}
        require("VAULT_MAP.md" in desired and all(p == n.name for p, n in notes.items()), "Bad manifest")
        self.target()
        base = "repos/" + self.repo + "/git/"
        head, tree, remote = self.tip()
        history = remote
        if migrate:
            # Relocate the first CAT_CAS snapshot under its correct vault prefix once.
            require("INDEX.md" in remote and "VAULT_MAP.md" not in remote
                    and all("AGI/AGS/CAT_CAS/"+p in desired for p in remote), "Not a CAT_CAS snapshot")
            history, tree = {}, None
        else:
            require("VAULT_MAP.md" in remote, "Expected a Shizzle snapshot")
        changes = sorted(p for p, sha in desired.items() if history.get(p) != sha)
        if changes:
            new_tree = self.upload(base, tree, notes, changes, set(remote.values()))
            proposed = self.tree(new_tree)
            require(proposed == history | desired, "Proposed Git tree differs from approved file set")
            self.target()
            commit = self.api(base+"commits", {"message": self.message(proposed),
                              "tree": new_tree, "parents": [head]})
            self.api(base+"refs/heads/main", {"sha": commit["sha"], "force": False}, "PATCH")
            head, _, remote = self.tip()
            require(head == commit["sha"], "Unexpected branch tip")
        require(all(remote.get(p) == sha for p, sha in desired.items()), "Git blob mismatch")
        print(f"Verified {len(desired)} files, {len(changes)} updates, "
              f"{len(remote.keys()-desired.keys())} retained. Private {self.repo} at {head}", flush=True)


def select():
    notes, held = collect()
    if held:
        print(f"Held back {len(held)} files for size, hardlinks or credential review.", file=sys.stderr)
    return notes


def watch(backup):
    """Monitor the selected directories with Gio. Coalesce saves and retry offline failures."""
    from gi.repository import Gio, GLib
    monitors = {}
    pending = None
    verified = None

    def schedule(seconds):
        nonlocal pending
        if pending is not None:
            GLib.source_remove(pending)
        pending = GLib.timeout_add_seconds(seconds, refresh)

    def changed(monitor, path, other, event):
        if path and path.get_basename().startswith("workspace") and path.get_parent().get_basename() == ".obsidian":
            return
        if event != Gio.FileMonitorEvent.ATTRIBUTE_CHANGED:
            schedule(10)

    def refresh():
        nonlocal pending, verified
        pending = None
        try:
            wanted = set(folders())
            for d in monitors.keys()-wanted:
                monitors.pop(d).cancel()
            for d in wanted-monitors.keys():
                m = Gio.File.new_for_path(str(d)).monitor_directory(Gio.FileMonitorFlags.NONE, None)
                m.connect("changed", changed)
                monitors[d] = m
            notes = select()
            current = fingerprint({p: n.blob for p, n in notes.items()})
            if current != verified:
                backup.sync(notes)
                verified = current
        except (ValueError, OSError, RuntimeError, subprocess.SubprocessError) as error:
            print(f"Sync paused. Retrying in five minutes. {error}", file=sys.stderr, flush=True)
            schedule(300)
        return False

    refresh()
    GLib.MainLoop().run()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, help="Private GitHub owner/name")
    parser.add_argument("--id", type=int, required=True, help="Pinned GitHub repository ID")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--migrate", action="store_true")
    mode.add_argument("--sync", action="store_true")
    mode.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    owner, name = args.repo.split("/")
    backup = Backup(owner, name, args.id)
    if args.watch:
        watch(backup)
    else:
        notes = select()
        if args.migrate or args.sync:
            backup.sync(notes, args.migrate)
        else:
            print(f"Preview only: {len(notes)} eligible files, {sum(len(n.data) for n in notes.values())} bytes")


if __name__ == "__main__":
    main()
