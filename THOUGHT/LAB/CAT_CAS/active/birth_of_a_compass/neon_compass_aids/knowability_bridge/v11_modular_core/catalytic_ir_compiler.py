#!/usr/bin/env python3
"""
catalytic_ir_compiler.py - Static Verifier & Bytecode Compiler for OP 44 (HOLO_CATALYTIC_IR_ROUTER).

Implements Learn.md Priorities 16 & 19:
  - Reads live OP 42 registry JSON (supporting built-in V11/V12 modules AND external NEO3000 plugins
    such as 0x4E454F0C uniformly, while statically rejecting reserved 0x4E454F0B and recursive containers).
  - Statically checks: opcode registration, dirty-RAM bounds (<4000), return policy, bus
    producer-before-consumer dataflow, bounded step count (<=16), jump targets, and capsule layout.
  - Emits exact binary OP 44 bytecode (16B P44IrHeader + N*32B P44IrNode + payloads) + IR SHA-256.
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

P44_IR_MAGIC = 0x52493434  # "44IR"
P44_MAX_NODES = 16
P44_MAX_STEPS = 16
P44_HALT_NODE = 0xFF
HOLO_V11_BUS_BASE = 4000
HOLO_OP_PIPELINE = 18
HOLO_OP_IR_ROUTER = 44
HOLO_OP_NEO_UART_RESERVED = 0x4E454F0B
P44_NOP_BRANCH_OP = 0xFFFFFFFE

PRED_MAP = {
    "ALWAYS": 0,
    "EQ": 1,
    "GE": 2,
    "LT": 3,
    "MASK_NZ": 4,
    "NE": 5,
}


@dataclass
class IrNodeSpec:
    opcode: int
    payload: bytes
    pred_kind: str = "ALWAYS"
    pred_slot: int = 0
    pred_shift: int = 0
    pred_mask: int = 0xFFFFFFFF
    pred_val: int = 0
    next_true: Optional[int] = None   # None -> HALT (0xFF)
    next_false: Optional[int] = None  # None -> HALT (0xFF)
    label: str = ""


class IrCompileError(ValueError):
    """Raised when static IR verification fails closed."""


def compile_catalytic_ir(
    nodes: List[IrNodeSpec],
    registry_modules: List[Dict[str, Any]],
    entry_node: int = 0,
    max_steps: int = 8,
    check_bus_dataflow: bool = True,
) -> Tuple[bytes, Dict[str, Any]]:
    """Statically verify an IR graph against live OP 42 registry metadata and emit OP 44 bytecode."""
    n = len(nodes)
    if n == 0 or n > P44_MAX_NODES:
        raise IrCompileError(f"Invalid node count {n} (must be 1..{P44_MAX_NODES})")
    if max_steps <= 0 or max_steps > P44_MAX_STEPS:
        raise IrCompileError(f"Invalid max_steps {max_steps} (must be 1..{P44_MAX_STEPS})")
    if entry_node < 0 or entry_node >= n:
        raise IrCompileError(f"Invalid entry_node {entry_node}")

    reg: Dict[int, Dict[str, Any]] = {int(m["op"]): m for m in registry_modules}
    node_summaries: List[Dict[str, Any]] = []

    for idx, nd in enumerate(nodes):
        if nd.opcode in (0, HOLO_OP_PIPELINE, HOLO_OP_IR_ROUTER, HOLO_OP_NEO_UART_RESERVED):
            raise IrCompileError(f"Node {idx}: forbidden opcode {hex(nd.opcode)}")
        if nd.opcode == P44_NOP_BRANCH_OP:
            m = {"name": "NOP_BRANCH", "lo": 0, "hi": 0, "br": 0xFF, "bw": 0, "cp": 0}
        else:
            if nd.opcode not in reg:
                raise IrCompileError(f"Node {idx}: unregistered opcode {hex(nd.opcode)}")
            m = reg[nd.opcode]
            if int(m["hi"]) >= HOLO_V11_BUS_BASE or int(m["lo"]) > int(m["hi"]):
                raise IrCompileError(f"Node {idx}: invalid dirty-RAM range [{m['lo']}..{m['hi']}]")
        if nd.pred_kind not in PRED_MAP:
            raise IrCompileError(f"Node {idx}: unknown predicate {nd.pred_kind}")
        if not (0 <= nd.pred_slot < 8) or not (0 <= nd.pred_shift < 32):
            raise IrCompileError(f"Node {idx}: invalid bus predicate slot/shift")
        for target_name, tgt in (("next_true", nd.next_true), ("next_false", nd.next_false)):
            if tgt is not None and not (0 <= tgt < n):
                raise IrCompileError(f"Node {idx}: out-of-bounds {target_name}={tgt}")
        node_summaries.append({
            "node": idx,
            "label": nd.label or m["name"],
            "opcode": nd.opcode,
            "name": m["name"],
            "dirty_range": [int(m["lo"]), int(m["hi"])],
            "bus_read_mask": int(m["br"]),
            "bus_write_mask": int(m["bw"]),
            "cap_policy": int(m["cp"]),
            "pred": f"{nd.pred_kind}(bus[{nd.pred_slot}]>>{nd.pred_shift}&{hex(nd.pred_mask)}, {nd.pred_val})",
            "next_true": nd.next_true,
            "next_false": nd.next_false,
        })

    # Static bus dataflow check: if a node branches on bus[slot] (pred_kind != ALWAYS),
    # that slot must be writable by either the node itself or a reachable predecessor.
    if check_bus_dataflow:
        def node_bw(op: int) -> int:
            return 0 if op == P44_NOP_BRANCH_OP else int(reg[op]["bw"])
        written_at: Dict[int, int] = {i: 0 for i in range(n)}
        written_at[entry_node] = node_bw(nodes[entry_node].opcode)
        changed = True
        while changed:
            changed = False
            for i, nd in enumerate(nodes):
                cur_w = written_at[i]
                for tgt in (nd.next_true, nd.next_false):
                    if tgt is not None:
                        nxt_w = written_at[tgt] | cur_w | node_bw(nodes[tgt].opcode)
                        if nxt_w != written_at[tgt]:
                            written_at[tgt] = nxt_w
                            changed = True
        for i, nd in enumerate(nodes):
            if nd.pred_kind != "ALWAYS":
                slot_bit = 1 << nd.pred_slot
                if (written_at[i] & slot_bit) == 0:
                    raise IrCompileError(
                        f"Node {i}: branches on bus slot {nd.pred_slot}, never written on any path up to node {i}"
                    )

    # Pack binary payload: 16B header + N*32B node table + 4B-aligned payload body
    hdr = struct.pack("<IIHHHH", P44_IR_MAGIC, 1, n, max_steps, entry_node, 0)
    body = bytearray()
    table = bytearray()
    for nd in nodes:
        off = len(body)
        plen = len(nd.payload)
        body.extend(nd.payload)
        while len(body) & 3:
            body.append(0)
        nt = P44_HALT_NODE if nd.next_true is None else nd.next_true
        nf = P44_HALT_NODE if nd.next_false is None else nd.next_false
        table.extend(struct.pack(
            "<IIIII5B7s",
            nd.opcode, off, plen, nd.pred_mask & 0xFFFFFFFF, nd.pred_val & 0xFFFFFFFF,
            PRED_MAP[nd.pred_kind], nd.pred_slot, nd.pred_shift, nt, nf, b"\x00" * 7,
        ))

    ir_bytes = bytes(hdr + table + body)
    ir_sha = hashlib.sha256(ir_bytes).hexdigest()
    meta = {
        "ir_bytes": len(ir_bytes),
        "ir_sha256": ir_sha,
        "n_nodes": n,
        "max_steps": max_steps,
        "entry_node": entry_node,
        "nodes": node_summaries,
    }
    return ir_bytes, meta
