#!/usr/bin/env python3
"""run_savant.py - Run SubQ Savant 4M context via opencode on chunked packs.

Usage:
  python3 THOUGHT/LAB/CAT_CAS/SAVANT_PACK/run_savant.py \
    --prompt THOUGHT/LAB/CAT_CAS/SAVANT_PACK/PROMPT_PASS1_BRAIN.md \
    --out THOUGHT/LAB/CAT_CAS/SAVANT_PACK/_generated/SAVANT_PASS1_SYNTHESIS.md \
    THOUGHT/LAB/CAT_CAS/SAVANT_PACK/_generated/PACK_BRAIN_PART1.md \
    THOUGHT/LAB/CAT_CAS/SAVANT_PACK/_generated/PACK_BRAIN_PART2.md
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
LAB_ROOT = SCRIPT_DIR.parent.parent


def main() -> int:
    parser = argparse.ArgumentParser(description="Run SubQ Savant via opencode on pack files.")
    parser.add_argument("--model", default="subq/subq-savant-1.4", help="opencode provider/model")
    parser.add_argument("--prompt", required=True, help="Path to Markdown prompt file")
    parser.add_argument("--out", required=True, help="Output Markdown path for Savant response")
    parser.add_argument("--title", default="CAT_CAS Savant Synthesis", help="opencode session title")
    parser.add_argument("--cwd", default=None, help="Working directory for opencode (default: THOUGHT/LAB)")
    parser.add_argument("files", nargs="+", help="One or more pack files (<10 MiB each)")
    args = parser.parse_args()

    work_dir = Path(args.cwd).resolve() if args.cwd else LAB_ROOT

    prompt_path = Path(args.prompt).resolve()
    out_path = Path(args.out).resolve()
    raw_log = out_path.with_suffix(".raw.jsonl")
    attach_files = [str(Path(f).resolve()) for f in args.files]

    prompt_text = prompt_path.read_text(encoding="utf-8")
    cmd = [
        "opencode",
        "run",
        "--auto",
        "--format",
        "json",
        "--title",
        args.title,
        "-m",
        args.model,
    ]
    for fpath in attach_files:
        cmd.extend(["-f", fpath])
    cmd.append(prompt_text)

    print(f"Launching {args.model} with {len(attach_files)} attached pack file(s)...", flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=str(work_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    text_chunks = []
    meta = {}
    errors = []
    raw_log.parent.mkdir(parents=True, exist_ok=True)
    with raw_log.open("w", encoding="utf-8") as lf:
        assert proc.stdout is not None
        for line in proc.stdout:
            lf.write(line)
            lf.flush()
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            ev_type = ev.get("type")
            if ev_type == "text":
                chunk = ev.get("part", {}).get("text", "")
                if chunk:
                    text_chunks.append(chunk)
            elif ev_type == "step_finish":
                meta = ev.get("part", {})
            elif ev_type == "error":
                errors.append(ev)
                print("SAVANT_ERROR:", json.dumps(ev), flush=True)

    stderr_out = proc.stderr.read() if proc.stderr else ""
    rc = proc.wait()
    full_md = "".join(text_chunks).strip()
    if full_md:
        tmp = out_path.with_suffix(out_path.suffix + ".tmp")
        tmp.write_text(full_md + "\n", encoding="utf-8")
        tmp.replace(out_path)
    print(f"EXIT_CODE={rc} OUTPUT_CHARS={len(full_md)} META={json.dumps(meta)}", flush=True)
    if stderr_out.strip():
        print("STDERR_TAIL:", stderr_out[-800:], flush=True)
    return 1 if errors or rc != 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
