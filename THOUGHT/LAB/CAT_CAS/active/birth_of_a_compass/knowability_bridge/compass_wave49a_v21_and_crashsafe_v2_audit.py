#!/usr/bin/env python3
"""Wave 49A: Independent V21 Audit + Hardened cat_crashsafe_v2.h Boundary Fuzzer.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: .venv-linux/bin/python -B -W error THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/knowability_bridge/compass_wave49a_v21_and_crashsafe_v2_audit.py

Reads V21 (v21_unified_hypercore/) strictly read-only, independently replays V21's
non-abelian S_5 Barrington / Heisenberg H_3 / Compass 64-rack gates via cat_nonabelian.h
(including a skip-uncompute negative control), audits V21's /dev/shm shm_open calls and
memory-ordering fences, and runs neo_crashsafe_v2_fuzzer.c across EVERY single atomic
instruction boundary of atomic_mutate (steps 0..8) and atomic_set_cursor (steps 0..5).

Default mode writes all build/output scratch to LAW/CONTRACTS/_runs/_tmp/wave49a/ and
never mutates the frozen JSON artifact unless --freeze is passed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

SCRIPT_DIR = Path(__file__).resolve().parent
COMPASS_DIR = SCRIPT_DIR.parent
REPO_ROOT = COMPASS_DIR.parents[4]
V21_DIR = COMPASS_DIR / "neon_compass_aids" / "v21_unified_hypercore"
BRIDGE_DIR = COMPASS_DIR / "neon_compass_aids" / "neo_catalytic_bridge"
SCRATCH_DIR = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp" / "wave49a"
FROZEN_JSON = SCRIPT_DIR / "compass_wave49a_v21_and_crashsafe_v2_audit.json"


V21_NONABELIAN_REPLAY_C = r"""
#define _POSIX_C_SOURCE 200809L
#include "cat_nonabelian.h"
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static const uint32_t K256[64] = {
    0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
    0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
    0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
    0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
    0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
    0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
    0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
    0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
};

static inline uint32_t ror32(uint32_t x, unsigned n) { return (x >> n) | (x << (32u - n)); }

static void sha256_buf(const uint8_t *buf, size_t len, uint8_t out[32]) {
    uint32_t st[8] = {
        0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,
        0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u
    };
    uint8_t blk[64];
    uint32_t bi = 0u;
    for (size_t i = 0; i < len; i++) {
        blk[bi++] = buf[i];
        if (bi == 64u) {
            uint32_t w[64];
            for (unsigned j = 0; j < 16u; j++)
                w[j] = ((uint32_t)blk[4*j]<<24)|((uint32_t)blk[4*j+1]<<16)|((uint32_t)blk[4*j+2]<<8)|(uint32_t)blk[4*j+3];
            for (unsigned j = 16u; j < 64u; j++) {
                uint32_t x = w[j-15u], y = w[j-2u];
                w[j] = w[j-16u] + (ror32(x,7)^ror32(x,18)^(x>>3)) + w[j-7u] + (ror32(y,17)^ror32(y,19)^(y>>10));
            }
            uint32_t a=st[0],b=st[1],c=st[2],d=st[3],e=st[4],f=st[5],g=st[6],h=st[7];
            for (unsigned j = 0; j < 64u; j++) {
                uint32_t S1 = ror32(e,6)^ror32(e,11)^ror32(e,25), ch = (e&f)^((~e)&g), t1 = h+S1+ch+K256[j]+w[j];
                uint32_t S0 = ror32(a,2)^ror32(a,13)^ror32(a,22), maj = (a&b)^(a&c)^(b&c), t2 = S0+maj;
                h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
            }
            st[0]+=a; st[1]+=b; st[2]+=c; st[3]+=d; st[4]+=e; st[5]+=f; st[6]+=g; st[7]+=h;
            bi = 0u;
        }
    }
    uint64_t bitlen = (uint64_t)len * 8ULL;
    blk[bi++] = 0x80u;
    if (bi > 56u) {
        while (bi < 64u) blk[bi++] = 0u;
        uint32_t w[64];
        for (unsigned j = 0; j < 16u; j++)
            w[j] = ((uint32_t)blk[4*j]<<24)|((uint32_t)blk[4*j+1]<<16)|((uint32_t)blk[4*j+2]<<8)|(uint32_t)blk[4*j+3];
        for (unsigned j = 16u; j < 64u; j++) {
            uint32_t x = w[j-15u], y = w[j-2u];
            w[j] = w[j-16u] + (ror32(x,7)^ror32(x,18)^(x>>3)) + w[j-7u] + (ror32(y,17)^ror32(y,19)^(y>>10));
        }
        uint32_t a=st[0],b=st[1],c=st[2],d=st[3],e=st[4],f=st[5],g=st[6],h=st[7];
        for (unsigned j = 0; j < 64u; j++) {
            uint32_t S1 = ror32(e,6)^ror32(e,11)^ror32(e,25), ch = (e&f)^((~e)&g), t1 = h+S1+ch+K256[j]+w[j];
            uint32_t S0 = ror32(a,2)^ror32(a,13)^ror32(a,22), maj = (a&b)^(a&c)^(b&c), t2 = S0+maj;
            h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
        }
        st[0]+=a; st[1]+=b; st[2]+=c; st[3]+=d; st[4]+=e; st[5]+=f; st[6]+=g; st[7]+=h;
        bi = 0u;
    }
    while (bi < 56u) blk[bi++] = 0u;
    for (int j = 7; j >= 0; j--) blk[56u + (unsigned)(7 - j)] = (uint8_t)((bitlen >> (j * 8)) & 0xFFu);
    {
        uint32_t w[64];
        for (unsigned j = 0; j < 16u; j++)
            w[j] = ((uint32_t)blk[4*j]<<24)|((uint32_t)blk[4*j+1]<<16)|((uint32_t)blk[4*j+2]<<8)|(uint32_t)blk[4*j+3];
        for (unsigned j = 16u; j < 64u; j++) {
            uint32_t x = w[j-15u], y = w[j-2u];
            w[j] = w[j-16u] + (ror32(x,7)^ror32(x,18)^(x>>3)) + w[j-7u] + (ror32(y,17)^ror32(y,19)^(y>>10));
        }
        uint32_t a=st[0],b=st[1],c=st[2],d=st[3],e=st[4],f=st[5],g=st[6],h=st[7];
        for (unsigned j = 0; j < 64u; j++) {
            uint32_t S1 = ror32(e,6)^ror32(e,11)^ror32(e,25), ch = (e&f)^((~e)&g), t1 = h+S1+ch+K256[j]+w[j];
            uint32_t S0 = ror32(a,2)^ror32(a,13)^ror32(a,22), maj = (a&b)^(a&c)^(b&c), t2 = S0+maj;
            h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
        }
        st[0]+=a; st[1]+=b; st[2]+=c; st[3]+=d; st[4]+=e; st[5]+=f; st[6]+=g; st[7]+=h;
    }
    for (unsigned k = 0; k < 8u; k++) {
        out[4*k]=(uint8_t)(st[k]>>24); out[4*k+1]=(uint8_t)(st[k]>>16);
        out[4*k+2]=(uint8_t)(st[k]>>8); out[4*k+3]=(uint8_t)(st[k]&0xFFu);
    }
}

int main(void) {
    S5Table s5;
    s5_init(&s5);
    static uint64_t live[16384];
    for (uint32_t i = 0U; i < 16384U; i++) {
        live[i] = ((uint64_t)i * 0x9E3779B97F4A7C15ULL) ^ 0x123456789ABCDEF0ULL;
    }
    uint8_t sha0[32], sha1[32], sha_kill[32];
    sha256_buf((const uint8_t *)live, sizeof(live), sha0);

    uint64_t gates = 0ULL;
    uint32_t relu_ok = 0U, cmp_ok = 0U, d4_ok = 0U, rack_comm = 0U, rack_na = 0U;

    BoolNode relu_nodes[4] = {
        { BNODE_VAR, 0U, -1, -1 }, { BNODE_NOT, 0U, 0, -1 },
        { BNODE_VAR, 1U, -1, -1 }, { BNODE_AND, 0U, 1, 2 },
    };
    for (uint32_t i = 0U; i < 256U; i++) {
        int32_t x = (int32_t)i - 128;
        int32_t tru = (x >= 0) ? x : 0;
        uint8_t sign = (x < 0) ? 1U : 0U;
        uint16_t ux = (uint16_t)(int16_t)x, out_u = 0U;
        for (uint32_t b = 0U; b < 15U; b++) {
            uint8_t vars[2] = { sign, (uint8_t)((ux >> b) & 1U) };
            if (s5_catalytic_bool_eval(&s5, relu_nodes, 3, vars, &live[i], &gates)) out_u |= (uint16_t)(1U << b);
        }
        if ((int32_t)out_u == tru) relu_ok++;
    }

    BoolNode cmp_nodes[15] = {
        { BNODE_VAR, 0U, -1, -1 }, { BNODE_VAR, 1U, -1, -1 }, { BNODE_VAR, 2U, -1, -1 },
        { BNODE_VAR, 3U, -1, -1 }, { BNODE_VAR, 4U, -1, -1 }, { BNODE_VAR, 5U, -1, -1 },
        { BNODE_VAR, 6U, -1, -1 }, { BNODE_VAR, 7U, -1, -1 },
        { BNODE_OR, 0U, 0, 1 }, { BNODE_AND, 0U, 2, 8 }, { BNODE_OR, 0U, 3, 9 },
        { BNODE_OR, 0U, 4, 10 }, { BNODE_AND, 0U, 5, 11 }, { BNODE_OR, 0U, 6, 12 }, { BNODE_OR, 0U, 7, 13 },
    };
    for (uint32_t x = 0U; x < 256U; x++) {
        uint8_t vars[8];
        for (uint32_t b = 0U; b < 8U; b++) vars[b] = (uint8_t)((x >> b) & 1U);
        if (s5_catalytic_bool_eval(&s5, cmp_nodes, 14, vars, &live[1024U + x], &gates) == (x >= 37U ? 1U : 0U)) cmp_ok++;
    }

    BoolNode d4_nodes[17] = {
        { BNODE_VAR, 0U, -1, -1 }, { BNODE_VAR, 1U, -1, -1 }, { BNODE_VAR, 2U, -1, -1 }, { BNODE_VAR, 3U, -1, -1 },
        { BNODE_VAR, 4U, -1, -1 }, { BNODE_VAR, 5U, -1, -1 }, { BNODE_VAR, 6U, -1, -1 }, { BNODE_VAR, 7U, -1, -1 },
        { BNODE_NOT, 0U, 3, -1 }, { BNODE_NOT, 0U, 6, -1 }, { BNODE_AND, 0U, 0, 1 }, { BNODE_AND, 0U, 2, 8 },
        { BNODE_OR, 0U, 10, 11 }, { BNODE_AND, 0U, 4, 5 }, { BNODE_AND, 0U, 9, 7 }, { BNODE_OR, 0U, 13, 14 },
        { BNODE_AND, 0U, 12, 15 },
    };
    for (uint32_t m = 0U; m < 256U; m++) {
        uint8_t v[8];
        for (uint32_t b = 0U; b < 8U; b++) v[b] = (uint8_t)((m >> b) & 1U);
        uint8_t tru = (uint8_t)((((v[0] & v[1]) | (v[2] & (1U - v[3]))) & ((v[4] & v[5]) | ((1U - v[6]) & v[7]))) & 1U);
        if (s5_catalytic_bool_eval(&s5, d4_nodes, 16, v, &live[2048U + m], &gates) == tru) d4_ok++;
    }

    const uint32_t c = CAT21_PM44_C0;
    const uint64_t q = c21_q(c);
    uint64_t bh = c21_find_valid_beta(live + 4096U, 3U, c, 0U);
    live[4096U] += bh; live[4097U] += bh; live[4098U] += bh;
    uint64_t rz0 = c21_mod(live[4098U], c), exp_dot = 0ULL;
    for (uint32_t k = 0U; k < 256U; k++) {
        uint64_t xk = (uint64_t)((k * 37U + 11U) & 0x3FFU) + 1ULL;
        uint64_t yk = (uint64_t)((k * 53U + 19U) & 0x3FFU) + 1ULL;
        heisenberg_h3_catalytic_mul_acc(&live[4096U], &live[4097U], &live[4098U], xk, yk, c);
        exp_dot = (exp_dot + xk * yk) % q;
    }
    uint64_t got_dot = c21_sub_rem(c21_mod(live[4098U], c), rz0, c);
    int h3_ok = (got_dot == exp_dot);
    live[4098U] = c21_sub_mod_val(live[4098U], got_dot, c);
    live[4096U] -= bh; live[4097U] -= bh; live[4098U] -= bh;

    for (uint32_t r = 0U; r < 64U; r++) {
        int is_na = (r & 1U) ? 1 : 0;
        uint8_t g = (uint8_t)((r * 19U + 7U) % 120U), gi = s5.inv[g];
        uint8_t X = s5.mul[s5.mul[g][s5.alpha_id]][gi];
        uint8_t Y = is_na ? s5.mul[s5.mul[g][s5.beta_id]][gi] : s5.mul[X][X];
        uint8_t x5 = 0U, y5 = 0U;
        for (int k = 0; k < 5; k++) { x5 = s5.mul[x5][X]; y5 = s5.mul[y5][Y]; }
        if (x5 != y5) rack_comm++;
        uint64_t *wp = &live[8192U + r];
        uint64_t bw = s5_find_shift_word(*wp);
        *wp += bw;
        uint8_t r0 = (uint8_t)(*wp % 120ULL);
        s5_apply_gate_word(&s5, wp, X); s5_apply_gate_word(&s5, wp, Y);
        s5_apply_gate_word(&s5, wp, s5.inv[X]); s5_apply_gate_word(&s5, wp, s5.inv[Y]);
        int det = (((uint8_t)(*wp % 120ULL)) != r0) ? 1 : 0;
        s5_apply_gate_word(&s5, wp, Y); s5_apply_gate_word(&s5, wp, X);
        s5_apply_gate_word(&s5, wp, s5.inv[Y]); s5_apply_gate_word(&s5, wp, s5.inv[X]);
        *wp -= bw;
        if (det == is_na) rack_na++;
    }

    sha256_buf((const uint8_t *)live, sizeof(live), sha1);
    int sha_exact = (memcmp(sha0, sha1, 32U) == 0);

    /* Negative control: apply one S_5 gate WITHOUT uncomputing -> SHA-256 MUST fail! */
    uint64_t bw_nc = s5_find_shift_word(live[0]);
    live[0] += bw_nc;
    s5_apply_gate_word(&s5, &live[0], s5.sigma_id);
    live[0] -= bw_nc;
    sha256_buf((const uint8_t *)live, sizeof(live), sha_kill);
    int skip_uncompute_detected = (memcmp(sha0, sha_kill, 32U) != 0);

    printf("{\"s5_relu_exact\":%u,\"s5_cmp37_exact\":%u,\"s5_depth4_exact\":%u,"
           "\"s5_total_group_gates\":%" PRIu64 ",\"h3_dot_exact\":%s,"
           "\"compass_comm_resolved\":%u,\"compass_nonabelian_resolved\":%u,"
           "\"tape_sha256_restored\":%s,\"skip_uncompute_detected\":%s}\n",
           relu_ok, cmp_ok, d4_ok, gates, h3_ok ? "true" : "false",
           rack_comm, rack_na, sha_exact ? "true" : "false",
           skip_uncompute_detected ? "true" : "false");
    return (relu_ok == 256U && cmp_ok == 256U && d4_ok == 256U && h3_ok &&
            rack_comm == 0U && rack_na == 64U && sha_exact && skip_uncompute_detected) ? 0 : 1;
}
"""


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def grep_lines(path: Path, pattern: str) -> List[int]:
    rx = re.compile(pattern)
    out: List[int] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if rx.search(line):
            out.append(lineno)
    return out


def compile_and_run_c(src: Path, exe: Path, include_dirs: List[Path], extra_flags: List[str]) -> Dict[str, Any]:
    cmd = ["gcc", "-O3", "-std=c11", "-Wall", "-Wextra", "-Werror"]
    for inc in include_dirs:
        cmd.extend(["-I", str(inc)])
    cmd.extend([str(src), "-o", str(exe)])
    cmd.extend(extra_flags)
    comp = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if comp.returncode != 0:
        raise RuntimeError(f"Compile failed for {src.name}:\n{comp.stderr}")
    run = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
    if run.returncode != 0:
        raise RuntimeError(f"Run failed for {exe.name} (rc={run.returncode}):\n{run.stdout}\n{run.stderr}")
    return json.loads(run.stdout.strip())


def run_audit(freeze: bool) -> Dict[str, Any]:
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    v21_c = V21_DIR / "v21_unified_hypercore.c"
    v21_h = V21_DIR / "cat_nonabelian.h"
    v21_json = V21_DIR / "v21_unified_hypercore_results.json"
    fuzzer_c = BRIDGE_DIR / "neo_crashsafe_v2_fuzzer.c"
    v2_h = BRIDGE_DIR / "cat_crashsafe_v2.h"

    v21_json_sha_before = sha256_file(v21_json)
    v21_data = json.loads(v21_json.read_text(encoding="utf-8"))

    # Static audit of V21 C sources (read-only)
    v21_shm_open_lines = grep_lines(v21_c, r"\bshm_open\s*\(")
    v21_c_acquire_fence_lines = grep_lines(v21_c, r"atomic_thread_fence\s*\(\s*memory_order_acquire\s*\)")
    v21_h_acquire_fence_lines = grep_lines(v21_h, r"atomic_thread_fence\s*\(\s*memory_order_acquire\s*\)")
    v21_h_dead_pid_lines = grep_lines(v21_h, r"c21_pid_alive\s*\(")
    v2_shm_open_lines = grep_lines(v2_h, r"\bshm_open\s*\(")

    # Replay V21 Pillar 2 non-abelian gates directly via read-only cat_nonabelian.h
    probe_src = SCRATCH_DIR / "v21_nonabelian_replay.c"
    probe_exe = SCRATCH_DIR / "v21_nonabelian_replay"
    probe_src.write_text(V21_NONABELIAN_REPLAY_C, encoding="utf-8")
    v21_replay = compile_and_run_c(probe_src, probe_exe, [V21_DIR], [])

    # Compile and run Wave 49A exhaustive instruction-boundary SIGKILL fuzzer
    fuzzer_exe = SCRATCH_DIR / "neo_crashsafe_v2_fuzzer"
    fuzzer_res = compile_and_run_c(fuzzer_c, fuzzer_exe, [BRIDGE_DIR], ["-pthread"])

    v21_json_sha_after = sha256_file(v21_json)
    assert v21_json_sha_before == v21_json_sha_after, "V21 frozen JSON unexpectedly mutated"

    result: Dict[str, Any] = {
        "schema_version": "wave49a_v21_and_crashsafe_v2_audit_v1",
        "research_gate": "diagnostic independent audit of v21 nonabelian gates and exhaustive crashsafe v2 instruction boundary fuzzer",
        "v21_read_only_audit": {
            "v21_results_sha256": v21_json_sha_before,
            "v21_results_untouched": v21_json_sha_before == v21_json_sha_after,
            "v21_claimed_s5_total_group_gates": v21_data["pillar2_3_4_unified_hypercore"]["nonabelian_breakthrough"]["s5_total_group_gates"],
            "v21_claimed_pipelined_overhead_x": v21_data["pillar2_3_4_unified_hypercore"]["layer_pipelined_serving"]["v21_overhead_x"],
            "v21_shm_open_lines": v21_shm_open_lines,
            "v21_c_acquire_fence_lines": v21_c_acquire_fence_lines,
            "v21_h_acquire_fence_lines": v21_h_acquire_fence_lines,
            "v21_h_dead_pid_lines": v21_h_dead_pid_lines,
            "independent_pillar2_replay": v21_replay,
            "s5_gates_exact_match": (
                v21_replay["s5_total_group_gates"]
                == v21_data["pillar2_3_4_unified_hypercore"]["nonabelian_breakthrough"]["s5_total_group_gates"]
            ),
        },
        "crashsafe_v2_audit": {
            "cat_crashsafe_v2_shm_open_lines": v2_shm_open_lines,
            "fuzzer_results": fuzzer_res,
            "v1_step6_torn_bug_reproduced": (
                fuzzer_res["without_pre_set_cursor"]["v1_step6_torn_count"] > 0
                and fuzzer_res["without_pre_set_cursor"]["v1_first_torn_step"] == 6
            ),
            "v1_set_cursor_beta_window_torn": fuzzer_res["set_cursor_beta_crash_window"]["v1_torn_reads"] > 0,
            "v2_set_cursor_beta_window_closed": (
                fuzzer_res["set_cursor_beta_crash_window"]["v2_torn_reads"] == 0
                and fuzzer_res["set_cursor_beta_crash_window"]["v2_recovered_exact"] is True
            ),
            "v2_zero_torn_reads_sampled_boundaries": (
                fuzzer_res["without_pre_set_cursor"]["v2_torn_reads"] == 0
                and fuzzer_res["with_pre_set_cursor"]["v2_torn_reads"] == 0
            ),
            "v2_all_sampled_boundaries_sha256_and_hdr_recovered": (
                fuzzer_res["without_pre_set_cursor"]["v2_recover_fail"] == 0
                and fuzzer_res["with_pre_set_cursor"]["v2_recover_fail"] == 0
                and fuzzer_res["without_pre_set_cursor"]["v2_hdr_invariants_fail"] == 0
                and fuzzer_res["with_pre_set_cursor"]["v2_hdr_invariants_fail"] == 0
                and fuzzer_res["without_pre_set_cursor"]["v2_recover_ok"]
                == fuzzer_res["without_pre_set_cursor"]["sampled_boundaries_checked"]
                and fuzzer_res["with_pre_set_cursor"]["v2_recover_ok"]
                == fuzzer_res["with_pre_set_cursor"]["sampled_boundaries_checked"]
            ),
            "v2_recover_refuses_live_worker": bool(fuzzer_res["recover_refuses_live_worker"]),
            "v2_stable_seq_rejected_unstable": fuzzer_res["stable_seq_unstable_rejections"] > 0,
            "v2_live_fork_sigkill_verified": (
                fuzzer_res["live_fork_sigkill"]["live_concurrent_errs"] == 0
                and fuzzer_res["live_fork_sigkill"]["post_sigkill_errs"] == 0
                and fuzzer_res["live_fork_sigkill"]["sha256_recovered_exact"] is True
            ),
        },
        "audit_scope_notes": {
            "v21_pillar2_replay_uses_v21_header": True,
            "v21_pillar3_4_not_reexecuted_here": True,
            "v21_shm_open_observed_as_peer_finding": len(v21_shm_open_lines) > 0,
        },
        "all_invariants_passed": False,
    }
    result["all_invariants_passed"] = bool(
        result["v21_read_only_audit"]["v21_results_untouched"]
        and result["v21_read_only_audit"]["s5_gates_exact_match"]
        and result["v21_read_only_audit"]["independent_pillar2_replay"]["tape_sha256_restored"]
        and result["v21_read_only_audit"]["independent_pillar2_replay"]["skip_uncompute_detected"]
        and len(v2_shm_open_lines) == 0
        and result["crashsafe_v2_audit"]["v1_step6_torn_bug_reproduced"]
        and result["crashsafe_v2_audit"]["v1_set_cursor_beta_window_torn"]
        and result["crashsafe_v2_audit"]["v2_set_cursor_beta_window_closed"]
        and result["crashsafe_v2_audit"]["v2_zero_torn_reads_sampled_boundaries"]
        and result["crashsafe_v2_audit"]["v2_all_sampled_boundaries_sha256_and_hdr_recovered"]
        and result["crashsafe_v2_audit"]["v2_recover_refuses_live_worker"]
        and result["crashsafe_v2_audit"]["v2_stable_seq_rejected_unstable"]
        and result["crashsafe_v2_audit"]["v2_live_fork_sigkill_verified"]
    )

    out_path = FROZEN_JSON if freeze else (SCRATCH_DIR / FROZEN_JSON.name)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for p in (probe_src, probe_exe, fuzzer_exe):
        p.unlink(missing_ok=True)
    return result


def main(argv: List[str]) -> int:
    ap = argparse.ArgumentParser(description="Wave 49A V21 + CrashSafe v2 Audit")
    ap.add_argument("--freeze", action="store_true", help="Write canonical frozen JSON artifact")
    args = ap.parse_args(argv)
    res = run_audit(freeze=args.freeze)
    print(json.dumps(res, indent=2))
    return 0 if res["all_invariants_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
