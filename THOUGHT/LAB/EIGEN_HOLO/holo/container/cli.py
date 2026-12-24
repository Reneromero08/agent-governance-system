"""cli.py - Unified .holo command-line tool (inspect, verify, scan, diff, pack-dir, import-v14, import-hfs4).

Run from THOUGHT/LAB:
  python -B -m EIGEN_HOLO.holo.container.cli inspect <path.holo>
  python -B -m EIGEN_HOLO.holo.container.cli verify <path.holo>
  python -B -m EIGEN_HOLO.holo.container.cli scan <directory>
  python -B -m EIGEN_HOLO.holo.container.cli diff <v5.holo> <gen_a> <gen_b>
  python -B -m EIGEN_HOLO.holo.container.cli pack-dir <src_dir> <out.holo>
  python -B -m EIGEN_HOLO.holo.container.cli import-v14 <src_path_or_dir> <out.holo>
  python -B -m EIGEN_HOLO.holo.container.cli import-hfs4 <in_hfs4.holo> <out_v5.holo>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from .holo_v5 import HoloDriveV5
from .universal import (
    import_hfs4_into_v5,
    import_image_holo_into_v5,
    import_v14_into_v5,
    inspect_holo,
    scan_holo_directory,
    verify_holo,
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="holo", description="Unified .holo v5 (HFS5) & cross-format inspector CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="Detect format and inspect any .holo file")
    p_ins.add_argument("path", type=Path)
    p_ins.add_argument("--full-audit", action="store_true")

    p_ver = sub.add_parser("verify", help="Run fail-closed integrity verification on a .holo file")
    p_ver.add_argument("path", type=Path)

    p_sc = sub.add_parser("scan", help="Scan a directory tree and classify all .holo files by format")
    p_sc.add_argument("root", type=Path)
    p_sc.add_argument("--limit", type=int, default=None)

    p_df = sub.add_parser("diff", help="Diff two generations inside an HFS5 .holo file")
    p_df.add_argument("path", type=Path)
    p_df.add_argument("gen_a", type=int)
    p_df.add_argument("gen_b", type=int)

    p_pk = sub.add_parser("pack-dir", help="Ingest a source directory into a new HFS5 .holo drive")
    p_pk.add_argument("src_dir", type=Path)
    p_pk.add_argument("out_holo", type=Path)
    p_pk.add_argument("--max-files", type=int, default=256)

    p_v14 = sub.add_parser("import-v14", help="Import CAT_CAS_HOLO_GEOMETRY v1.4.0 .holo file(s) into HFS5")
    p_v14.add_argument("src", type=Path)
    p_v14.add_argument("out_holo", type=Path)

    p_h4 = sub.add_parser("import-hfs4", help="Losslessly migrate an HFS4 .holo drive into HFS5")
    p_h4.add_argument("in_hfs4", type=Path)
    p_h4.add_argument("out_v5", type=Path)

    p_img = sub.add_parser("import-image", help="Import a legacy PCA or Fourier image .holo into HFS5")
    p_img.add_argument("in_image_holo", type=Path)
    p_img.add_argument("out_v5", type=Path)

    p_cmp = sub.add_parser("compact", help="Garbage-collect unreachable blocks in an HFS5 .holo drive")
    p_cmp.add_argument("src", type=Path)
    p_cmp.add_argument("--out", type=Path, default=None)
    p_cmp.add_argument("--keep-gens", type=int, nargs="*", default=None)

    return p


def run_cli(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cmd == "inspect":
        res = inspect_holo(args.path, full_audit=args.full_audit)
    elif args.cmd == "verify":
        res = verify_holo(args.path)
    elif args.cmd == "scan":
        res = scan_holo_directory(args.root, limit=args.limit)
    elif args.cmd == "diff":
        res = HoloDriveV5.diff_generations(args.path, args.gen_a, args.gen_b)
    elif args.cmd == "pack-dir":
        drv, res = HoloDriveV5.from_directory(args.src_dir, args.out_holo, max_files=args.max_files)
        drv.close()
    elif args.cmd == "import-v14":
        drv = HoloDriveV5.create(args.out_holo, note="v1.4.0 import genesis")
        try:
            res = import_v14_into_v5(drv, args.src)
        finally:
            drv.close()
    elif args.cmd == "import-hfs4":
        drv, res = import_hfs4_into_v5(args.in_hfs4, args.out_v5)
        drv.close()
    elif args.cmd == "import-image":
        drv = HoloDriveV5.create(args.out_v5, note="image import genesis")
        try:
            res = import_image_holo_into_v5(drv, args.in_image_holo)
        finally:
            drv.close()
    elif args.cmd == "compact":
        res = HoloDriveV5.compact(args.src, out_path=args.out, keep_generations=args.keep_gens)
    else:
        parser.error(f"Unknown command: {args.cmd}")
        return 2
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(run_cli())
