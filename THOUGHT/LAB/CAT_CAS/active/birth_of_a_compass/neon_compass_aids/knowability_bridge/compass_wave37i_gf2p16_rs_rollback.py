"""
FRAME: bridge
CONSTRUCTION INPUTS: deterministic 4096 x 32-bit seeded tape, GF(2^16) primitive polynomial 0x1100B, compact RS profiles t=4,8,16, SHA-256 domain-separated rollback receipts
VERIFICATION INPUTS: bit-sliced vs naive syndrome and Chien checks, exact recovery at all weights 0..t with 20 trials per weight, overflow refusal at weights t+1,t+2,t+4,32,64, 78-case V16 ceiling spectrum, catalytic restore equality and SHA-256 negative controls
CARRIER: catalytic_tape
GEOMETRY: 16384-byte tape as two interleaved 4096-symbol GF(2^16) codewords with Berlekamp-Massey, Chien search, and Forney decoding
TAPE-NATIVE LOOP: borrow -> disturb -> extract -> restore -> verify
REPRO: python3 -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_wave37i_gf2p16_rs_rollback.py
HARDWARE DEPENDENCY: none
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: break V16 2-word rollback ceiling with compact GF(2^16) Reed-Solomon multi-word codec
BRANCH_STATUS: OPEN
OFF_MOONSHOT: standalone knowability_bridge module only
"""

import hashlib
import json
import os
import random
import struct
import sys
import time

N_WORDS = 4096
WORD_BITS = 32
TAPE_BYTES = 16384
SYMBOL_BITS = 16
SYMBOL_MASK = 0xFFFF
FIELD_ORDER = 65535
FIELD_POLY = 0x1100B
FIELD_LOW = 0x100B
BLOCKS = N_WORDS // 8
ALL_MASK = (1 << N_WORDS) - 1
MASK64 = 0xFFFFFFFFFFFFFFFF
PACK_FMT = "<%dI" % N_WORDS
DOMAIN = b"AGS-WAVE37I-GF2P16-RS-ROLLBACK-V1"

EXP = []
LOG = []
BITPACK = []
MUL_DEPS = []
SYN_MASKS = []
CHIEN_MASKS = []


def init_gf():
    global EXP, LOG
    exp = [0] * (2 * FIELD_ORDER)
    log = [0] * 65536
    x = 1
    for i in range(FIELD_ORDER):
        exp[i] = x
        log[x] = i
        x <<= 1
        if x & 0x10000:
            x ^= FIELD_POLY
    if x != 1:
        raise AssertionError("GF(2^16) alpha order check failed at 65535")
    for q in (3, 5, 17, 257):
        if exp[FIELD_ORDER // q] == 1:
            raise AssertionError("GF(2^16) primitive order subcheck failed")
    for i in range(FIELD_ORDER, 2 * FIELD_ORDER):
        exp[i] = exp[i - FIELD_ORDER]
    EXP = exp
    LOG = log


def gf_mul(a, b):
    if a == 0 or b == 0:
        return 0
    return EXP[LOG[a] + LOG[b]]


def gf_inv(a):
    if a == 0:
        raise ZeroDivisionError("GF inverse of zero")
    return EXP[FIELD_ORDER - LOG[a]]


def init_bitpack():
    global BITPACK
    table = [[0] * 256 for _ in range(8)]
    for k in range(8):
        row = table[k]
        for v in range(256):
            packed = 0
            vv = v
            p = 0
            while vv:
                if vv & 1:
                    packed |= 1 << (8 * p + k)
                vv >>= 1
                p += 1
            row[v] = packed
    BITPACK = table


def init_mul_deps():
    global MUL_DEPS
    deps = [[[] for _ in range(16)] for _ in range(16)]
    for p in range(16):
        v = 1 << p
        for q in range(16):
            for b in range(16):
                if (v >> b) & 1:
                    deps[q][b].append(p)
            v = ((v << 1) & 0xFFFF) ^ (FIELD_LOW if (v & 0x8000) else 0)
    MUL_DEPS = deps


def build_power_bitplanes(e):
    if e == 0:
        base = [0] * 16
        base[0] = ALL_MASK
        return base
    exp = EXP
    m = FIELD_ORDER
    vals = [0] * N_WORDS
    logp = 0
    for i in range(N_WORDS):
        vals[i] = exp[logp]
        logp += e
        if logp >= m:
            logp -= m
    out = [bytearray(BLOCKS) for _ in range(16)]
    t0, t1, t2, t3, t4, t5, t6, t7 = BITPACK
    for blk in range(BLOCKS):
        b = blk << 3
        v0 = vals[b]
        v1 = vals[b + 1]
        v2 = vals[b + 2]
        v3 = vals[b + 3]
        v4 = vals[b + 4]
        v5 = vals[b + 5]
        v6 = vals[b + 6]
        v7 = vals[b + 7]
        lo_pack = (
            t0[v0 & 255] | t1[v1 & 255] | t2[v2 & 255] | t3[v3 & 255]
            | t4[v4 & 255] | t5[v5 & 255] | t6[v6 & 255] | t7[v7 & 255]
        )
        hi_pack = (
            t0[v0 >> 8] | t1[v1 >> 8] | t2[v2 >> 8] | t3[v3 >> 8]
            | t4[v4 >> 8] | t5[v5 >> 8] | t6[v6 >> 8] | t7[v7 >> 8]
        )
        for p in range(8):
            sh = p << 3
            out[p][blk] = (lo_pack >> sh) & 255
            out[p + 8][blk] = (hi_pack >> sh) & 255
    return [int.from_bytes(x, "little") for x in out]


def derive_mul_masks(base):
    masks = [[0] * 16 for _ in range(16)]
    deps = MUL_DEPS
    for q in range(16):
        row = masks[q]
        depq = deps[q]
        for b in range(16):
            acc = 0
            for p in depq[b]:
                acc ^= base[p]
            row[b] = acc
    return masks


def precompute_masks():
    global SYN_MASKS, CHIEN_MASKS
    syn = [None]
    for j in range(1, 33):
        base = build_power_bitplanes(j)
        qm = derive_mul_masks(base)
        bm = [[qm[q][b] for q in range(16)] for b in range(16)]
        syn.append(bm)
    SYN_MASKS = syn
    chi = []
    for k in range(17):
        e = 0 if k == 0 else FIELD_ORDER - k
        base = build_power_bitplanes(e)
        chi.append(derive_mul_masks(base))
    CHIEN_MASKS = chi


def pack_tape(tape):
    return struct.pack(PACK_FMT, *tape)


def hash_raw(raw, t):
    h = hashlib.sha256()
    h.update(DOMAIN)
    h.update(struct.pack("<HHI", N_WORDS, t, FIELD_POLY))
    h.update(raw)
    return h.digest()


def hash_tape(tape, t):
    return hash_raw(pack_tape(tape), t)


def transpose_byte_stream(s):
    out = [bytearray(BLOCKS) for _ in range(8)]
    t0, t1, t2, t3, t4, t5, t6, t7 = BITPACK
    for blk in range(BLOCKS):
        b = blk << 3
        packed = (
            t0[s[b]] | t1[s[b + 1]] | t2[s[b + 2]] | t3[s[b + 3]]
            | t4[s[b + 4]] | t5[s[b + 5]] | t6[s[b + 6]] | t7[s[b + 7]]
        )
        out[0][blk] = packed & 255
        out[1][blk] = (packed >> 8) & 255
        out[2][blk] = (packed >> 16) & 255
        out[3][blk] = (packed >> 24) & 255
        out[4][blk] = (packed >> 32) & 255
        out[5][blk] = (packed >> 40) & 255
        out[6][blk] = (packed >> 48) & 255
        out[7][blk] = (packed >> 56) & 255
    return [int.from_bytes(x, "little") for x in out]


def raw_to_bitplanes(raw):
    s0 = raw[0::4]
    s1 = raw[1::4]
    s2 = raw[2::4]
    s3 = raw[3::4]
    lo_planes = transpose_byte_stream(s0) + transpose_byte_stream(s1)
    hi_planes = transpose_byte_stream(s2) + transpose_byte_stream(s3)
    return lo_planes, hi_planes


def tape_to_bitplanes(tape):
    return raw_to_bitplanes(pack_tape(tape))


def syndromes_from_bitplanes(lo_planes, hi_planes, t):
    count = 2 * t
    out_lo = [0] * count
    out_hi = [0] * count
    syn = SYN_MASKS
    lp = lo_planes
    hp = hi_planes
    for j in range(1, count + 1):
        mask_b = syn[j]
        vlo = 0
        vhi = 0
        for b in range(16):
            mlist = mask_b[b]
            alo = 0
            ahi = 0
            for m, a, h in zip(mlist, lp, hp):
                alo ^= a & m
                ahi ^= h & m
            if alo.bit_count() & 1:
                vlo |= 1 << b
            if ahi.bit_count() & 1:
                vhi |= 1 << b
        out_lo[j - 1] = vlo
        out_hi[j - 1] = vhi
    return out_lo, out_hi


def naive_syndromes_from_tape(tape, t):
    count = 2 * t
    out_lo = [0] * count
    out_hi = [0] * count
    exp = EXP
    log = LOG
    m = FIELD_ORDER
    for j in range(1, count + 1):
        slo = 0
        shi = 0
        for i, w in enumerate(tape):
            logp = (i * j) % m
            lo = w & 0xFFFF
            hi = w >> 16
            if lo:
                slo ^= exp[log[lo] + logp]
            if hi:
                shi ^= exp[log[hi] + logp]
        out_lo[j - 1] = slo
        out_hi[j - 1] = shi
    return out_lo, out_hi


def berlekamp_massey(synd, t):
    n_syn = len(synd)
    C = [1]
    B = [1]
    L = 0
    m = 1
    b = 1
    for n in range(n_syn):
        d = synd[n]
        max_i = L
        if max_i > n:
            max_i = n
        for i in range(1, max_i + 1):
            ci = C[i] if i < len(C) else 0
            if ci and synd[n - i]:
                d ^= gf_mul(ci, synd[n - i])
        if d == 0:
            m += 1
        else:
            T = C[:]
            coef = gf_mul(d, gf_inv(b))
            need = len(B) + m
            if len(C) < need:
                C.extend([0] * (need - len(C)))
            for j in range(len(B)):
                bj = B[j]
                if bj:
                    C[j + m] ^= gf_mul(coef, bj)
            if 2 * L <= n:
                L = n + 1 - L
                B = T
                b = d
                m = 1
            else:
                m += 1
    if len(C) < L + 1:
        C.extend([0] * (L + 1 - len(C)))
    else:
        C = C[:L + 1]
    return C, L


def find_error_positions(C, L):
    vplanes = [0] * 16
    chi = CHIEN_MASKS
    for k in range(L + 1):
        lam = C[k] if k < len(C) else 0
        if lam == 0:
            continue
        row = chi[k]
        q = 0
        lv = lam
        while lv:
            if lv & 1:
                masks_q = row[q]
                for b, mb in enumerate(masks_q):
                    vplanes[b] ^= mb
            lv >>= 1
            q += 1
    combined = 0
    for v in vplanes:
        combined |= v
    root_mask = (~combined) & ALL_MASK
    roots = []
    m = root_mask
    while m:
        lsb = m & -m
        roots.append(lsb.bit_length() - 1)
        m ^= lsb
    return roots


def naive_chien_roots(C, L):
    roots = []
    exp = EXP
    for i in range(N_WORDS):
        z = 1 if i == 0 else exp[FIELD_ORDER - i]
        val = 0
        for k in range(L, -1, -1):
            val = gf_mul(val, z) ^ C[k]
        if val == 0:
            roots.append(i)
    return roots


def verify_correction_syndromes(corrections, delta, t):
    exp = EXP
    log = LOG
    m = FIELD_ORDER
    for j in range(1, 2 * t + 1):
        acc = 0
        for pos, mag in corrections:
            if mag:
                acc ^= exp[log[mag] + ((pos * j) % m)]
        if acc != delta[j - 1]:
            return False
    return True


def decode_interleave(delta, t):
    C, L = berlekamp_massey(delta, t)
    if L > t:
        return False, "bm_degree_exceeds_t", []
    if L == 0:
        if any(delta):
            return False, "bm_zero_nonzero_delta", []
        return True, "ok", []
    roots = find_error_positions(C, L)
    if len(roots) != L:
        return False, "chien_root_count_mismatch", []
    m = 2 * t
    omega = [0] * m
    for i in range(m):
        acc = 0
        maxk = L if L < i else i
        for k in range(maxk + 1):
            ck = C[k]
            if ck and delta[i - k]:
                acc ^= gf_mul(ck, delta[i - k])
        omega[i] = acc
    corr = []
    exp = EXP
    for pos in roots:
        z = 1 if pos == 0 else exp[FIELD_ORDER - pos]
        om = 0
        for idx in range(m - 1, -1, -1):
            om = gf_mul(om, z) ^ omega[idx]
        der = 0
        z2 = gf_mul(z, z)
        zpow = 1
        for k in range(1, L + 1, 2):
            ck = C[k]
            if ck:
                der ^= gf_mul(ck, zpow)
            zpow = gf_mul(zpow, z2)
        if der == 0:
            return False, "forney_zero_derivative", []
        mag = gf_mul(om, gf_inv(der))
        if mag == 0:
            return False, "forney_zero_magnitude", []
        corr.append((pos, mag))
    return True, "ok", corr


def make_profile(name, t):
    synd = 2 * t
    rs_bytes = synd * 2 * 2
    total = rs_bytes + 32
    return {
        "name": name,
        "t": t,
        "syndromes_per_interleave": synd,
        "rs_bytes": rs_bytes,
        "sha256_bytes": 32,
        "total_bytes": total,
        "reduction_vs_16384": round(float(TAPE_BYTES) / float(total), 6),
    }


def encode_tape(tape, profile):
    t = profile["t"]
    raw = pack_tape(tape)
    lo_planes, hi_planes = raw_to_bitplanes(raw)
    lo_syn, hi_syn = syndromes_from_bitplanes(lo_planes, hi_planes, t)
    digest = hash_raw(raw, t)
    return {
        "profile": profile["name"],
        "t": t,
        "lo_syn": tuple(lo_syn),
        "hi_syn": tuple(hi_syn),
        "sha256": digest,
    }


def decode_tape(tape, profile, state):
    t = profile["t"]
    raw = pack_tape(tape)
    lo_planes, hi_planes = raw_to_bitplanes(raw)
    recv_lo, recv_hi = syndromes_from_bitplanes(lo_planes, hi_planes, t)
    stored_lo = state["lo_syn"]
    stored_hi = state["hi_syn"]
    n2 = 2 * t
    delta_lo = [recv_lo[i] ^ stored_lo[i] for i in range(n2)]
    delta_hi = [recv_hi[i] ^ stored_hi[i] for i in range(n2)]
    ok, reason, corr_lo = decode_interleave(delta_lo, t)
    if not ok:
        return {"success": False, "reason": reason, "candidate": None}
    ok, reason, corr_hi = decode_interleave(delta_hi, t)
    if not ok:
        return {"success": False, "reason": reason, "candidate": None}
    if not verify_correction_syndromes(corr_lo, delta_lo, t):
        return {"success": False, "reason": "candidate_syndrome_mismatch_lo", "candidate": None}
    if not verify_correction_syndromes(corr_hi, delta_hi, t):
        return {"success": False, "reason": "candidate_syndrome_mismatch_hi", "candidate": None}
    if corr_lo or corr_hi:
        cand = list(tape)
        for pos, mag in corr_lo:
            cand[pos] ^= mag
        for pos, mag in corr_hi:
            cand[pos] ^= (mag << 16)
        cand_raw = pack_tape(cand)
    else:
        cand = list(tape)
        cand_raw = raw
    if hash_raw(cand_raw, t) != state["sha256"]:
        return {"success": False, "reason": "sha256_mismatch", "candidate": None}
    return {
        "success": True,
        "reason": "ok",
        "candidate": cand,
        "corrections_lo": corr_lo,
        "corrections_hi": corr_hi,
    }


def state_size_check(profile, state):
    t = profile["t"]
    lo_blob = struct.pack("<%dH" % (2 * t), *state["lo_syn"])
    hi_blob = struct.pack("<%dH" % (2 * t), *state["hi_syn"])
    return len(lo_blob) + len(hi_blob) + len(state["sha256"])


def make_clean_tape(seed):
    state = seed & MASK64
    tape = [0] * N_WORDS
    for i in range(N_WORDS):
        state = (state + 0x9E3779B97F4A7C15) & MASK64
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        z ^= z >> 31
        tape[i] = z & 0xFFFFFFFF
    return tape


def mutate_words(tape, positions, rng, both_halves=True):
    for pos in positions:
        old = tape[pos]
        old_lo = old & 0xFFFF
        old_hi = old >> 16
        while True:
            new = rng.getrandbits(32)
            if new == old:
                continue
            if both_halves:
                if (new & 0xFFFF) == old_lo:
                    continue
                if (new >> 16) == old_hi:
                    continue
            break
        tape[pos] = new


def clone_state(st):
    return {
        "profile": st["profile"],
        "t": st["t"],
        "lo_syn": list(st["lo_syn"]),
        "hi_syn": list(st["hi_syn"]),
        "sha256": bytes(st["sha256"]),
    }


def run_catalytic_cycle(clean, profile, states, rng):
    name = profile["name"]
    t = profile["t"]
    st0 = states[name]
    tape = clean[:]
    snapshot = list(tape)
    t0 = time.perf_counter()
    st = encode_tape(tape, profile)
    t1 = time.perf_counter()
    if st["lo_syn"] != st0["lo_syn"] or st["hi_syn"] != st0["hi_syn"] or st["sha256"] != st0["sha256"]:
        raise AssertionError("encode is not deterministic")
    w = t
    positions = rng.sample(range(N_WORDS), w)
    mutate_words(tape, positions, rng, True)
    dirty_snapshot = tape[:]
    t2 = time.perf_counter()
    res = decode_tape(tape, profile, st)
    t3 = time.perf_counter()
    if not res["success"]:
        raise AssertionError("catalytic cycle decode failed: " + res["reason"])
    corr_lo = res["corrections_lo"]
    corr_hi = res["corrections_hi"]
    tape[:] = res["candidate"]
    restored_equal = tape == snapshot
    sha_ok = hash_tape(tape, t) == st["sha256"]
    neg_tape = clean[:]
    neg_pos = rng.sample(range(N_WORDS), min(t, 3))
    mutate_words(neg_tape, neg_pos, rng, True)
    neg_before = neg_tape[:]
    bad_st = clone_state(st)
    bad_st["lo_syn"][0] ^= 1
    res_bad = decode_tape(neg_tape, profile, bad_st)
    neg_syn_refused = (
        (not res_bad["success"])
        and (res_bad["candidate"] is None)
        and (neg_tape == neg_before)
    )
    dig_st = clone_state(st)
    dg = bytearray(dig_st["sha256"])
    dg[0] ^= 1
    dig_st["sha256"] = bytes(dg)
    clean_copy = clean[:]
    res_dig = decode_tape(clean_copy, profile, dig_st)
    neg_dig_refused = (
        (not res_dig["success"])
        and (res_dig["reason"] == "sha256_mismatch")
        and (clean_copy == clean)
    )
    partial = dirty_snapshot[:]
    if corr_lo:
        for pos, mag in corr_lo[:-1]:
            partial[pos] ^= mag
        for pos, mag in corr_hi:
            partial[pos] ^= (mag << 16)
        omitted_kind = "lo"
        omitted = corr_lo[-1]
    else:
        for pos, mag in corr_hi[:-1]:
            partial[pos] ^= (mag << 16)
        omitted_kind = "hi"
        omitted = corr_hi[-1]
    omission_hash_mismatch = (
        (hash_tape(partial, t) != st["sha256"])
        and (partial != snapshot)
    )
    return {
        "profile": name,
        "t_words": t,
        "compact_total_bytes": profile["total_bytes"],
        "disturbed_words": w,
        "extract_lo_corrections": len(corr_lo),
        "extract_hi_corrections": len(corr_hi),
        "restore_equals_original": restored_equal,
        "sha256_after_restore_matches": sha_ok,
        "negative_control_syndrome_corruption_refused": neg_syn_refused,
        "negative_control_syndrome_reason": res_bad["reason"],
        "negative_control_digest_tamper_refused": neg_dig_refused,
        "negative_control_omitted_correction_hash_mismatch": omission_hash_mismatch,
        "negative_control_omitted_kind": omitted_kind,
        "negative_control_omitted_position": omitted[0],
        "encode_ms": round((t1 - t0) * 1000.0, 3),
        "decode_ms": round((t3 - t2) * 1000.0, 3),
    }


def run_stress_exact(clean, profiles, states, rng):
    all_stats = {}
    failures = []
    total_trials = 0
    total_exact = 0
    for prof in profiles:
        name = prof["name"]
        t = prof["t"]
        st = states[name]
        weight_stats = {}
        p_trials = 0
        p_exact = 0
        cat_counts = {
            "random_trials": 0,
            "clustered_trials": 0,
            "random_exact": 0,
            "clustered_exact": 0,
        }
        for w in range(t + 1):
            w_trials = 0
            w_exact = 0
            for trial in range(20):
                category = "random" if trial < 10 else "clustered"
                if w == 0:
                    positions = []
                elif category == "random":
                    positions = rng.sample(range(N_WORDS), w)
                else:
                    start = rng.randrange(0, N_WORDS - w + 1)
                    positions = list(range(start, start + w))
                tape = clean[:]
                mutate_words(tape, positions, rng, True)
                res = decode_tape(tape, prof, st)
                ok = False
                if res["success"]:
                    cand = res["candidate"]
                    if cand == clean and hash_tape(cand, t) == st["sha256"]:
                        tape[:] = cand
                        if tape == clean:
                            ok = True
                if ok:
                    w_exact += 1
                    p_exact += 1
                    total_exact += 1
                    cat_counts[category + "_exact"] += 1
                else:
                    failures.append(
                        {
                            "profile": name,
                            "weight": w,
                            "trial": trial,
                            "category": category,
                            "reason": res["reason"],
                        }
                    )
                w_trials += 1
                p_trials += 1
                total_trials += 1
                cat_counts[category + "_trials"] += 1
            weight_stats[str(w)] = {
                "trials": w_trials,
                "exact": w_exact,
                "random_trials": 10,
                "clustered_trials": 10,
            }
        all_stats[name] = {
            "t_words": t,
            "trials": p_trials,
            "exact_recovered": p_exact,
            "all_exact": p_exact == p_trials,
            "weights": weight_stats,
            "categories": cat_counts,
        }
    return {
        "profiles": all_stats,
        "total_trials": total_trials,
        "total_exact": total_exact,
        "all_exact": len(failures) == 0,
        "failures": failures[:10],
    }


def run_overflow(clean, profiles, states, rng):
    results = {}
    failures = []
    total_trials = 0
    total_refused = 0
    total_false = 0
    total_sha_refusals = 0
    trials_per_weight = 5
    for prof in profiles:
        name = prof["name"]
        t = prof["t"]
        st = states[name]
        weights = [t + 1, t + 2, t + 4, 32, 64]
        reason_counts = {}
        wstats = {}
        p_trials = 0
        p_refused = 0
        p_false = 0
        p_sha = 0
        p_unchanged_ok = True
        for w in weights:
            wt = 0
            wr = 0
            wf = 0
            for trial in range(trials_per_weight):
                positions = rng.sample(range(N_WORDS), w)
                tape = clean[:]
                mutate_words(tape, positions, rng, True)
                before = tape[:]
                res = decode_tape(tape, prof, st)
                unchanged = tape == before
                if not unchanged:
                    p_unchanged_ok = False
                    failures.append(
                        {"profile": name, "weight": w, "trial": trial, "error": "decoder_mutated_input"}
                    )
                if res["success"]:
                    p_false += 1
                    wf += 1
                    failures.append(
                        {"profile": name, "weight": w, "trial": trial, "error": "false_repair"}
                    )
                else:
                    p_refused += 1
                    wr += 1
                    reason = res["reason"]
                    reason_counts[reason] = reason_counts.get(reason, 0) + 1
                    if reason == "sha256_mismatch":
                        p_sha += 1
                wt += 1
                p_trials += 1
                total_trials += 1
            wstats[str(w)] = {"trials": wt, "refused": wr, "false_repairs": wf}
        results[name] = {
            "t_words": t,
            "weights_tested": weights,
            "trials": p_trials,
            "refused": p_refused,
            "false_repairs": p_false,
            "sha256_mismatch_refusals": p_sha,
            "tape_unchanged_on_refusal": p_unchanged_ok,
            "reason_counts": reason_counts,
            "weights": wstats,
        }
        total_refused += p_refused
        total_false += p_false
        total_sha_refusals += p_sha
    all_refused = (
        total_trials > 0
        and total_false == 0
        and total_refused == total_trials
        and len(failures) == 0
    )
    return {
        "profiles": results,
        "total_trials": total_trials,
        "total_refused": total_refused,
        "total_false_repairs": total_false,
        "total_sha256_mismatch_refusals": total_sha_refusals,
        "all_refused": all_refused,
        "failures": failures[:10],
    }


def run_spectrum(clean, profiles, states, v16_profile, v16_state, rng):
    weights = (
        [1] * 12
        + [2] * 24
        + [3, 4, 5, 6, 7, 8]
        + [3, 4, 5, 6, 7, 8, 3, 8]
        + [9, 10, 11, 12, 13, 14, 15, 16]
        + [9, 10, 12, 14, 15, 16]
        + [17, 20, 24, 28, 32, 40, 48, 64, 17, 24, 32, 48, 64, 80]
    )
    if len(weights) != 78:
        raise AssertionError("spectrum weight list must have 78 cases")
    b_prof = None
    c_prof = None
    for prof in profiles:
        if prof["name"] == "B_t8":
            b_prof = prof
        elif prof["name"] == "C_t16":
            c_prof = prof
    if b_prof is None or c_prof is None:
        raise AssertionError("missing B or C profile")
    prof_map = {
        "v16_t2": (v16_profile, v16_state),
        "B_t8": (b_prof, states["B_t8"]),
        "C_t16": (c_prof, states["C_t16"]),
    }
    solved = {"v16_t2": 0, "B_t8": 0, "C_t16": 0}
    by_weight = {}
    failures = []
    for idx, w in enumerate(weights):
        if (idx % 3 == 0) and w <= 64:
            start = rng.randrange(0, N_WORDS - w + 1)
            positions = list(range(start, start + w))
        else:
            positions = rng.sample(range(N_WORDS), w)
        tape = clean[:]
        mutate_words(tape, positions, rng, True)
        keyw = str(w)
        entry = by_weight.get(keyw)
        if entry is None:
            entry = {"count": 0, "v16_t2": 0, "B_t8": 0, "C_t16": 0}
            by_weight[keyw] = entry
        entry["count"] += 1
        for key in ("v16_t2", "B_t8", "C_t16"):
            prof, st = prof_map[key]
            res = decode_tape(tape, prof, st)
            expected = w <= prof["t"]
            if bool(res["success"]) != expected:
                failures.append(
                    {
                        "case": idx,
                        "weight": w,
                        "profile": key,
                        "expected": expected,
                        "got": res["success"],
                        "reason": res["reason"],
                    }
                )
                continue
            if res["success"]:
                if res["candidate"] != clean:
                    failures.append(
                        {
                            "case": idx,
                            "weight": w,
                            "profile": key,
                            "error": "restored_candidate_mismatch",
                        }
                    )
                else:
                    entry[key] += 1
                    solved[key] += 1
            elif res["candidate"] is not None:
                failures.append(
                    {
                        "case": idx,
                        "weight": w,
                        "profile": key,
                        "error": "refusal_returned_candidate",
                    }
                )
    len_weights = len(weights)
    all_expected = (
        len(failures) == 0
        and solved["v16_t2"] == 36
        and solved["B_t8"] == 50
        and solved["C_t16"] == 64
    )
    return {
        "cases": len_weights,
        "v16_reported_two_word_baseline": "36/78",
        "v16_t2_simulation_solved": solved["v16_t2"],
        "B_t8_solved": solved["B_t8"],
        "C_t16_solved": solved["C_t16"],
        "B_t8_refused": len_weights - solved["B_t8"],
        "C_t16_refused": len_weights - solved["C_t16"],
        "wide_gt16_cases": sum(1 for w in weights if w > 16),
        "by_weight": by_weight,
        "all_expected": all_expected,
        "failures": failures[:10],
    }


def main():
    start_time = time.perf_counter()
    tape_seed = 0x5737A16D
    rng_seed = 20261215
    init_gf()
    init_bitpack()
    init_mul_deps()
    precompute_masks()
    clean = make_clean_tape(tape_seed)
    profiles = [
        make_profile("A_t4", 4),
        make_profile("B_t8", 8),
        make_profile("C_t16", 16),
    ]
    v16_profile = make_profile("V16_T2_SIM", 2)
    expected_sizes = {"A_t4": 64, "B_t8": 96, "C_t16": 160}
    states = {}
    for prof in profiles:
        st = encode_tape(clean, prof)
        size = state_size_check(prof, st)
        if size != prof["total_bytes"] or size != expected_sizes[prof["name"]]:
            raise AssertionError("profile byte size mismatch")
        states[prof["name"]] = st
    v16_state = encode_tape(clean, v16_profile)
    naive_lo, naive_hi = naive_syndromes_from_tape(clean, 16)
    if (
        list(states["C_t16"]["lo_syn"]) != naive_lo
        or list(states["C_t16"]["hi_syn"]) != naive_hi
    ):
        raise AssertionError("masked syndromes differ from naive reference")
    p1 = 17
    p2 = 4001
    x1 = EXP[p1]
    x2 = EXP[p2]
    ctest = [1, x1 ^ x2, gf_mul(x1, x2)]
    roots_bs = find_error_positions(ctest, 2)
    roots_naive = naive_chien_roots(ctest, 2)
    if sorted(roots_bs) != sorted(roots_naive) or sorted(roots_bs) != [p1, p2]:
        raise AssertionError("masked Chien search differs from naive reference")
    rng = random.Random(rng_seed)
    cycle_records = []
    for prof in profiles:
        cycle_records.append(run_catalytic_cycle(clean, prof, states, rng))
    stress = run_stress_exact(clean, profiles, states, rng)
    overflow = run_overflow(clean, profiles, states, rng)
    spectrum = run_spectrum(clean, profiles, states, v16_profile, v16_state, rng)
    cycle_ok = all(
        rec["restore_equals_original"]
        and rec["sha256_after_restore_matches"]
        and rec["negative_control_syndrome_corruption_refused"]
        and rec["negative_control_digest_tamper_refused"]
        and rec["negative_control_omitted_correction_hash_mismatch"]
        for rec in cycle_records
    )
    stress_ok = (
        stress["all_exact"]
        and stress["total_trials"] == 620
        and stress["total_exact"] == 620
    )
    overflow_ok = overflow["all_refused"]
    spectrum_ok = spectrum["all_expected"]
    all_ok = cycle_ok and stress_ok and overflow_ok and spectrum_ok
    elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 3)
    profiles_json = {}
    for prof in profiles:
        profiles_json[prof["name"]] = dict(prof)
    timing = {
        "note": "wall-clock milliseconds for deterministic seeded workload",
        "catalytic_cycles": {
            rec["profile"]: {
                "encode_ms": rec["encode_ms"],
                "decode_ms": rec["decode_ms"],
                "decode_weight_words": rec["disturbed_words"],
            }
            for rec in cycle_records
        },
        "total_script_ms_before_write": elapsed_ms,
        "stress_decode_calls": stress["total_trials"],
        "overflow_decode_calls": overflow["total_trials"],
        "spectrum_decode_calls": spectrum["cases"] * 3,
    }
    receipt = {
        "schema": "AGS-WAVE37I-GF2P16-RS-ROLLBACK-V1",
        "status": "PASS" if all_ok else "FAIL",
        "assertions_passed": all_ok,
        "seeds": {"tape_seed": tape_seed, "rng_seed": rng_seed},
        "field": {
            "degree": 16,
            "polynomial_hex": "0x1100B",
            "order": FIELD_ORDER,
            "primitive_verified": True,
        },
        "tape": {
            "words": N_WORDS,
            "word_bits": WORD_BITS,
            "bytes": TAPE_BYTES,
            "interleaves": 2,
            "symbol_bits": SYMBOL_BITS,
            "symbols_per_interleave": N_WORDS,
        },
        "profiles": profiles_json,
        "reference_checks": {
            "masked_syndromes_equal_naive_all_32": True,
            "masked_chien_equals_naive_synthetic": True,
            "synthetic_roots": sorted(roots_bs),
        },
        "catalytic_cycles": cycle_records,
        "negative_controls": {
            "all_passed": cycle_ok,
            "syndrome_byte_corruption_refused": all(
                rec["negative_control_syndrome_corruption_refused"] for rec in cycle_records
            ),
            "sha256_digest_tamper_refused": all(
                rec["negative_control_digest_tamper_refused"] for rec in cycle_records
            ),
            "omitted_correction_hash_mismatch": all(
                rec["negative_control_omitted_correction_hash_mismatch"] for rec in cycle_records
            ),
        },
        "stress_exact": stress,
        "overflow_rejection": overflow,
        "spectrum_78": spectrum,
        "timing_benchmark": timing,
        "assertions_breakdown": {
            "field_primitive_order_65535": True,
            "profile_sizes_64_96_160": True,
            "catalytic_cycles_and_negative_controls": cycle_ok,
            "stress_exact_620_of_620": stress_ok,
            "overflow_rejection_false_repairs_zero": overflow_ok,
            "spectrum_78_expected_counts_36_50_64": spectrum_ok,
        },
    }
    out_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(out_dir, "compass_wave37i_gf2p16_rs_rollback_results.json")
    with open(out_path, "w", encoding="ascii") as f:
        json.dump(receipt, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    summary = {
        "status": receipt["status"],
        "profiles": {
            "A_t4": "64 B total (32 B RS + 32 B SHA-256), 256x smaller",
            "B_t8": "96 B total (64 B RS + 32 B SHA-256), 4x V16 words",
            "C_t16": "160 B total (128 B RS + 32 B SHA-256)",
        },
        "stress_exact": {
            "total_trials": stress["total_trials"],
            "total_exact": stress["total_exact"],
            "all_exact": stress["all_exact"],
        },
        "overflow_rejection": {
            "total_trials": overflow["total_trials"],
            "total_refused": overflow["total_refused"],
            "total_false_repairs": overflow["total_false_repairs"],
            "all_refused": overflow["all_refused"],
        },
        "spectrum_78": {
            "v16_reported": spectrum["v16_reported_two_word_baseline"],
            "v16_t2_simulation": spectrum["v16_t2_simulation_solved"],
            "B_t8": spectrum["B_t8_solved"],
            "C_t16": spectrum["C_t16_solved"],
            "wide_gt16_refused_by_C_t16": spectrum["C_t16_refused"],
            "all_expected": spectrum["all_expected"],
        },
        "negative_controls": receipt["negative_controls"],
        "timing_benchmark": timing,
        "receipt": out_path,
    }
    print(json.dumps(summary, sort_keys=True))
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
