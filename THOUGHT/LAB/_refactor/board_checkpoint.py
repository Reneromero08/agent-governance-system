"""Page receipts shared by CLI and MCP, and the optional compact CLI preview."""
import hashlib
import json
import re
from datetime import datetime

if __package__:
    from . import board, board_identity as identity
else:
    import board
    import board_identity as identity


SCHEMA = """
CREATE TABLE IF NOT EXISTS delivery_generation(
    reader TEXT PRIMARY KEY, token TEXT NOT NULL) WITHOUT ROWID;
"""


def receipt(db, reader, scope, page, cleared, rendered):
    """Reject an old acknowledgment even when the identical warning recurs after restoration."""
    # Read-only previews also work on databases from before this upgrade.
    generation = None
    if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='delivery_generation'").fetchone():
        generation = db.execute("SELECT token FROM delivery_generation WHERE reader=?", (reader,)).fetchone()
    context = [reader, generation, scope, [(e.key, e.version) for e in page], cleared, rendered]
    return hashlib.sha256(json.dumps(context, separators=(",", ":")).encode()).hexdigest()


def options(cmd):
    cmd.add_argument("--recover", action="store_true",
                     help="Only earlier direct matches to your chosen names. Requires --compact")
    cmd.add_argument("--after", metavar="YYYYMMDDHHMMSS", help="For --recover, only IDs after this UTC timestamp")
    cmd.add_argument("--compact", action="store_true", help="Preview an ID index. Repeat with --ack RECEIPT to record it")
    cmd.add_argument("--limit", type=int, help="Maximum items on this compact page. Others stay pending")
    cmd.add_argument("--ack", metavar="RECEIPT", help="Confirm exactly the compact page you read")


def validate(args):
    if args.recover and (not args.compact or args.plan is not None):
        raise ValueError("Use --recover with --compact and without --plan")
    if args.after is not None:
        if not args.recover or not re.fullmatch("[0-9]{14}", args.after):
            raise ValueError("Use --after YYYYMMDDHHMMSS with --recover")
        datetime.strptime(args.after, "%Y%m%d%H%M%S")
    if args.limit is not None and (not args.compact or args.limit < 1):
        raise ValueError("Use --compact --limit N with a positive item count")
    if args.compact and args.explain:
        raise ValueError("Use --explain separately from --compact")
    if args.ack is not None:
        if not args.compact or args.preview:
            raise ValueError("Use --compact --ack RECEIPT without --preview")
        if not re.fullmatch(r"[0-9a-f]{64}", args.ack):
            raise ValueError("Expected the full receipt from the last line of a compact preview")


def index(page, pending, cleared, limit):
    lines = [board.compact(e.brief or e.line) for e in page]
    if pending:
        more = "repeat checkpoint after acknowledgment" if limit else "checkpoint --all"
        lines.append(f"+{pending} pending ({more})")
    if cleared:
        lines.append(f"Rearm restored notices ({len(cleared)})")
    if page:
        lines.append("Open with --one ID · repeat checkpoint with")
    elif cleared:
        lines.append("Repeat checkpoint with")
    return "\n".join(lines) + "\n"


def present(db, args, profile, page, pending, cleared):
    """On confirmation return the displayed events, pending count and preview size to the transaction."""
    if not page and not cleared:
        if args.ack:
            raise ValueError("Page gone or already recorded. Preview again.")
        print("No updates.")
        return
    if args.limit:
        pending += max(0, len(page) - args.limit)
        page = page[:args.limit]
    text = index(page, pending, cleared, args.limit)
    # Recreate the receipt under the delivery lock. No preview or query is persisted.
    scope = ["cli-index-v1", profile["agent_id"], profile["identity_status"],
             identity.bound_id(db, args.reader), identity.paused(db, args.reader),
             args.lane, args.all, args.limit, args.no_enroll, args.plan]
    if args.recover:
        scope.extend(["recover", args.after])
    code = receipt(db, args.reader, scope, page, cleared, text)
    output = f"{text}--ack {code}\n"
    if args.ack is None:
        print(output, end="", flush=True)
        return
    if args.ack != code:
        raise ValueError("Compact page or identity changed. Preview again. No receipts advanced.")
    if profile["agent_id"] and not args.no_enroll:
        identity.bind_launcher(db, args.reader, profile["agent_id"])
    return page, pending, len(output.encode())
