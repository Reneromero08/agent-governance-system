"""
FRAME: bridge
CONSTRUCTION INPUTS: deterministic seed 20261216005901, 16384-byte seeded dirty tape, 256-byte fixed metadata budget, unstructured 8-byte keys and 32-bit values for M in {32,64,128,256,512}, one fixed 66-write router packet and three refusal fault classes
VERIFICATION INPUTS: exact SHA-256 tape and metadata restoration, omitted-undo and corruption negative controls, 64-checkpoint binding-swap reversal, predecessor rollback, successor suppression, and a hash-only ambiguity test
CARRIER: catalytic_tape
GEOMETRY: 2048 fixed 8-byte XOR accumulator slots over a seeded 16 KiB dirty tape with a 256-byte fixed header-plus-Bloom metadata block; router uses structured binding slots 0 and 1 plus 64 stream slots
TAPE-NATIVE LOOP: borrow -> disturb -> extract -> restore -> verify
REPRO: python3 -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_wave37g_op163_unstructured_router.py
HARDWARE DEPENDENCY: none
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: OP163 unstructured-key fixed-metadata catalytic associative memory and exact three-way ordinary/swap/refusal router certificate
BRANCH_STATUS: OPEN
OFF_MOONSHOT: limited standalone CPU simulation only; no neural encoder, no autonomous claim, no space advantage claim, no network access
"""

import hashlib
import json
import os
import sys

MASK64 = (1 << 64) - 1
MASK32 = (1 << 32) - 1
GAMMA = 0x9E3779B97F4A7C15
MUL1 = 0xBF58476D1CE4E5B9
MUL2 = 0x94D049BB133111EB

SEED = 20261216005901
TAPE_BYTES = 16384
SLOT_BYTES = 8
NUM_SLOTS = TAPE_BYTES // SLOT_BYTES
REDUNDANCY = 3

HEADER_BYTES = 32
BLOOM_BYTES = 224
METADATA_BYTES = HEADER_BYTES + BLOOM_BYTES
BLOOM_BITS = BLOOM_BYTES * 8
BLOOM_K = 3

M_VALUES = (32, 64, 128, 256, 512)
MAX_M = max(M_VALUES)

RAW_COUNT_BYTES = 8
RAW_ENTRY_BYTES = 12

ROUTER_STREAM_WRITES = 64
ROUTER_FAULT_INDEX = 16
ROUTER_FLIP_OFFSET = 0x2A7
ROUTER_FLIP_MASK = 0x01
ROUTER_FAULT_CLASSES = ("corrupt_digest", "malformed_key", "live_bit_flip")
EXPECTED_FAULT_REASONS = {
    "corrupt_digest": "corrupt_input_digest",
    "malformed_key": "malformed_key",
    "live_bit_flip": "live_bit_flip_detected",
}

ADDR_BIND_ALPHA = b"BIND_ALP"
ADDR_BIND_BETA = b"BIND_BET"
TOKEN_ALPHA = 0x1A2B3C4D5E6F7081
TOKEN_BETA = 0x8F7E6D5C4B3A2910

DOM_BLOOM = b"W37G-OP163-BLOOM-V1"
DOM_SLOT = b"W37G-OP163-SLOT-V1"
DOM_CHK = b"W37G-OP163-CHK-V1"
DOM_RAW_KEY0 = b"W37G-OP163-RAW-KEY0-V1"
DOM_RAW_KEY1 = b"W37G-OP163-RAW-KEY1-V1"

RECEIPT_NAME = "compass_wave37g_op163_unstructured_router_results.json"


class AssertionLedger:
    def __init__(self):
        self.total = 0
        self.failed = []

    def check(self, condition, label):
        self.total += 1
        ok = bool(condition)
        if not ok:
            self.failed.append(label)
        return ok


def hash_parts_int(domain, parts, digest_size):
    hasher = hashlib.blake2b(digest_size=digest_size)
    hasher.update(domain)
    for part in parts:
        hasher.update(part)
    return int.from_bytes(hasher.digest(), "little")


def splitmix64_at(seed, index):
    z = (int(seed) + ((int(index) + 1) * GAMMA)) & MASK64
    z = ((z ^ (z >> 30)) * MUL1) & MASK64
    z = ((z ^ (z >> 27)) * MUL2) & MASK64
    return (z ^ (z >> 31)) & MASK64


class SplitMixStream:
    def __init__(self, seed):
        self.seed = int(seed) & MASK64
        self.counter = 0

    def next_u64(self):
        result = splitmix64_at(self.seed, self.counter)
        self.counter += 1
        return result


def sha256_hex(data):
    return hashlib.sha256(bytes(data)).hexdigest()


def seeded_dirty_tape(seed):
    tape = bytearray(TAPE_BYTES)
    masked = int(seed) & MASK64
    for slot in range(NUM_SLOTS):
        value = splitmix64_at(masked, slot)
        offset = slot * SLOT_BYTES
        tape[offset:offset + SLOT_BYTES] = value.to_bytes(SLOT_BYTES, "little")
    return tape


def get_u64(buf, offset):
    return int.from_bytes(buf[offset:offset + 8], "little")


def put_u64(buf, offset, value):
    buf[offset:offset + 8] = (int(value) & MASK64).to_bytes(8, "little")


def metadata_baseline(seed):
    meta = bytearray(METADATA_BYTES)
    meta[0:4] = b"W37M"
    meta[4:8] = bytes((1, 0, 0, 0))
    meta[8:16] = (int(seed) & MASK64).to_bytes(8, "little")
    meta[16:20] = TAPE_BYTES.to_bytes(4, "little")
    meta[20:24] = METADATA_BYTES.to_bytes(4, "little")
    meta[24:32] = b"OP163FIX"
    return meta


def memory_bloom_indices(key):
    kb = bytes(key)
    indices = []
    for r in range(BLOOM_K):
        idx = hash_parts_int(DOM_BLOOM + bytes((r,)), (kb,), 8) % BLOOM_BITS
        indices.append(idx)
    return tuple(indices)


def memory_key_slots(key):
    kb = bytes(key)
    slots = []
    for r in range(REDUNDANCY):
        idx = hash_parts_int(DOM_SLOT + bytes((r,)), (kb,), 8) % NUM_SLOTS
        while idx in slots:
            idx = (idx + 1) % NUM_SLOTS
        slots.append(idx)
    return tuple(slots)


def memory_checksum(key, value):
    kb = bytes(key)
    vb = (int(value) & MASK32).to_bytes(4, "little")
    return hash_parts_int(DOM_CHK, (kb, vb), 4)


def memory_codeword(key, value):
    v = int(value) & MASK32
    c = memory_checksum(key, v)
    return v | (c << 32)


class FixedMetadataUnstructuredMemory:
    def __init__(self, seed=SEED):
        self.seed = int(seed) & MASK64
        self.tape = seeded_dirty_tape(self.seed)
        self.metadata = metadata_baseline(self.seed)
        self.metadata_budget_bytes = METADATA_BYTES

    def read_accumulator(self, slot):
        offset = slot * SLOT_BYTES
        current = get_u64(self.tape, offset)
        return (current ^ splitmix64_at(self.seed, slot)) & MASK64

    def xor_accumulator(self, slot, word):
        offset = slot * SLOT_BYTES
        current = get_u64(self.tape, offset)
        put_u64(self.tape, offset, current ^ (int(word) & MASK64))

    def bloom_add(self, key):
        for idx in memory_bloom_indices(key):
            byte_offset = HEADER_BYTES + idx // 8
            self.metadata[byte_offset] |= 1 << (idx % 8)

    def bloom_contains(self, key):
        for idx in memory_bloom_indices(key):
            byte_offset = HEADER_BYTES + idx // 8
            if (self.metadata[byte_offset] & (1 << (idx % 8))) == 0:
                return False
        return True

    def insert(self, key, value):
        kb = bytes(key)
        word = memory_codeword(kb, value)
        for slot in memory_key_slots(kb):
            self.xor_accumulator(slot, word)
        self.bloom_add(kb)

    def query(self, key):
        kb = bytes(key)
        if not self.bloom_contains(kb):
            return None
        valid = []
        for slot in memory_key_slots(kb):
            word = self.read_accumulator(slot)
            if word == 0:
                continue
            value = word & MASK32
            stored_checksum = (word >> 32) & MASK32
            if memory_checksum(kb, value) == stored_checksum:
                valid.append(value)
        if not valid:
            return None
        counts = {}
        for value in valid:
            counts[value] = counts.get(value, 0) + 1
        best_value = None
        best_count = -1
        for value in sorted(counts):
            if counts[value] > best_count:
                best_value = value
                best_count = counts[value]
        return best_value

    def undo(self, writes):
        items = list(writes)
        for key, value in reversed(items):
            kb = bytes(key)
            word = memory_codeword(kb, value)
            for slot in memory_key_slots(kb):
                self.xor_accumulator(slot, word)
        self.metadata[:] = metadata_baseline(self.seed)


class RawDualKeyBaseline:
    def __init__(self, budget_bytes=TAPE_BYTES + METADATA_BYTES):
        self.budget_bytes = int(budget_bytes)
        self.capacity = (self.budget_bytes - RAW_COUNT_BYTES) // RAW_ENTRY_BYTES
        self.buffer = bytearray(self.budget_bytes)
        self.entry_bytes = RAW_ENTRY_BYTES

    def _get_count(self):
        return int.from_bytes(self.buffer[0:RAW_COUNT_BYTES], "little")

    def _set_count(self, count):
        self.buffer[0:RAW_COUNT_BYTES] = int(count).to_bytes(RAW_COUNT_BYTES, "little")

    def _fingerprints(self, key):
        kb = bytes(key)
        return (
            hash_parts_int(DOM_RAW_KEY0, (kb,), 4),
            hash_parts_int(DOM_RAW_KEY1, (kb,), 4),
        )

    def insert(self, key, value):
        count = self._get_count()
        if count >= self.capacity:
            return False
        f0, f1 = self._fingerprints(key)
        offset = RAW_COUNT_BYTES + count * RAW_ENTRY_BYTES
        self.buffer[offset:offset + 4] = f0.to_bytes(4, "little")
        self.buffer[offset + 4:offset + 8] = f1.to_bytes(4, "little")
        self.buffer[offset + 8:offset + 12] = (int(value) & MASK32).to_bytes(4, "little")
        self._set_count(count + 1)
        return True

    def query(self, key):
        count = self._get_count()
        f0, f1 = self._fingerprints(key)
        for index in range(count):
            offset = RAW_COUNT_BYTES + index * RAW_ENTRY_BYTES
            if (int.from_bytes(self.buffer[offset:offset + 4], "little") == f0 and
                    int.from_bytes(self.buffer[offset + 4:offset + 8], "little") == f1):
                return int.from_bytes(self.buffer[offset + 8:offset + 12], "little")
        return None


def generate_unstructured_pairs(count, seed, forbidden=None):
    forbidden_set = set() if forbidden is None else set(forbidden)
    stream = SplitMixStream(seed)
    seen = set()
    result = []
    while len(result) < count:
        key = stream.next_u64().to_bytes(8, "little")
        value = stream.next_u64() & MASK32
        if key in seen or key in forbidden_set:
            continue
        seen.add(key)
        result.append((key, value))
    return result


def run_unstructured_memory_suite(ledger):
    baseline_bytes = bytes(seeded_dirty_tape(SEED))
    base_sha = sha256_hex(baseline_bytes)
    base_meta = bytes(metadata_baseline(SEED))
    present_pairs = generate_unstructured_pairs(MAX_M, SEED ^ 0x13579BDF2468ACE0)
    absent_pairs = generate_unstructured_pairs(
        MAX_M,
        SEED ^ 0x0F1E2D3C4B5A6978,
        forbidden={key for key, _value in present_pairs},
    )
    absent_keys = [key for key, _value in absent_pairs]

    rows = []
    for m in M_VALUES:
        mem = FixedMetadataUnstructuredMemory(SEED)
        ledger.check(bytes(mem.tape) == baseline_bytes, "memory_M%d_initial_tape_matches_seeded_dirty" % m)
        ledger.check(bytes(mem.metadata) == base_meta, "memory_M%d_initial_metadata_matches_baseline" % m)

        writes = list(present_pairs[:m])
        for key, value in writes:
            mem.insert(key, value)

        disturbed_bytes = bytes(mem.tape)
        disturbed_sha = sha256_hex(disturbed_bytes)
        disturbed_differs = disturbed_bytes != baseline_bytes and disturbed_sha != base_sha
        metadata_constant = len(mem.metadata) == METADATA_BYTES
        ledger.check(disturbed_differs, "memory_M%d_disturb_changes_tape" % m)
        ledger.check(metadata_constant, "memory_M%d_metadata_budget_exact" % m)

        correct = 0
        for key, value in writes:
            if mem.query(key) == value:
                correct += 1

        bloom_present = 0
        for key, _value in writes:
            if mem.bloom_contains(key):
                bloom_present += 1

        absent_bloom_fp = 0
        absent_query_fp = 0
        for key in absent_keys[:m]:
            if mem.bloom_contains(key):
                absent_bloom_fp += 1
            if mem.query(key) is not None:
                absent_query_fp += 1

        ledger.check(bloom_present == m, "memory_M%d_bloom_no_false_negatives" % m)
        if m == M_VALUES[0]:
            ledger.check(correct >= int(0.75 * m), "memory_M32_recall_floor")

        mem.undo(writes)
        restored_bytes = bytes(mem.tape)
        restored_sha = sha256_hex(restored_bytes)
        restored_exact = restored_bytes == baseline_bytes and restored_sha == base_sha
        meta_restored = bytes(mem.metadata) == base_meta and len(mem.metadata) == METADATA_BYTES
        ledger.check(restored_exact, "memory_M%d_restore_exact_sha256" % m)
        ledger.check(meta_restored, "memory_M%d_metadata_restored_exact" % m)

        neg_omit = FixedMetadataUnstructuredMemory(SEED)
        for key, value in writes:
            neg_omit.insert(key, value)
        neg_omit.undo(writes[:-1])
        omit_bytes = bytes(neg_omit.tape)
        omit_sha = sha256_hex(omit_bytes)
        omit_detected = omit_bytes != baseline_bytes and omit_sha != base_sha

        neg_corrupt = FixedMetadataUnstructuredMemory(SEED)
        for key, value in writes:
            neg_corrupt.insert(key, value)
        neg_corrupt.undo(writes)
        neg_corrupt.tape[123] ^= 0x01
        corrupt_bytes = bytes(neg_corrupt.tape)
        corrupt_sha = sha256_hex(corrupt_bytes)
        corrupt_detected = corrupt_bytes != baseline_bytes and corrupt_sha != base_sha

        ledger.check(omit_detected, "memory_M%d_omitted_undo_detected" % m)
        ledger.check(corrupt_detected, "memory_M%d_single_byte_corruption_detected" % m)

        rows.append({
            "M": m,
            "tape_bytes": len(mem.tape),
            "metadata_bytes": len(mem.metadata),
            "fixed_metadata_budget_bytes": METADATA_BYTES,
            "metadata_independent_of_M": len(mem.metadata) == METADATA_BYTES,
            "disturbed_sha256": disturbed_sha,
            "disturbed_differs_from_baseline": disturbed_differs,
            "extract_correct": correct,
            "extract_misses": m - correct,
            "recall_rate": correct / float(m),
            "bloom_insert_membership_rate": bloom_present / float(m),
            "bloom_absent_false_positive_rate": absent_bloom_fp / float(m),
            "query_absent_false_positive_rate": absent_query_fp / float(m),
            "restored_sha256": restored_sha,
            "restored_exact": restored_exact,
            "metadata_restored_exact": meta_restored,
            "catalytic_cycle": {
                "borrow": True,
                "disturb": disturbed_differs,
                "extract": True,
                "restore": restored_exact,
                "sha256_verify": restored_sha == base_sha,
            },
            "negative_controls": {
                "omitted_undo_sha256": omit_sha,
                "omitted_undo_detected": omit_detected,
                "single_byte_corruption_sha256": corrupt_sha,
                "single_byte_corruption_detected": corrupt_detected,
            },
        })

    raw_budget = TAPE_BYTES + METADATA_BYTES
    raw_rows = []
    for m in M_VALUES:
        raw = RawDualKeyBaseline(raw_budget)
        inserted = 0
        writes = present_pairs[:m]
        for key, value in writes:
            if raw.insert(key, value):
                inserted += 1
        raw_correct = 0
        for key, value in writes:
            if raw.query(key) == value:
                raw_correct += 1
        ledger.check(len(raw.buffer) == raw_budget, "raw_baseline_M%d_budget_exact" % m)
        ledger.check(inserted == m, "raw_baseline_M%d_fits" % m)
        ledger.check(raw_correct == m, "raw_baseline_M%d_exact_recall" % m)
        raw_rows.append({
            "M": m,
            "budget_bytes": len(raw.buffer),
            "entry_bytes": RAW_ENTRY_BYTES,
            "capacity": raw.capacity,
            "inserted": inserted,
            "extract_correct": raw_correct,
            "recall_rate": raw_correct / float(m),
        })

    metadata_sizes = sorted({row["metadata_bytes"] for row in rows})
    ledger.check(metadata_sizes == [METADATA_BYTES], "memory_metadata_budget_constant_across_all_M")

    raw_section = {
        "name": "raw_dual_key_matched_total_state_budget",
        "interpretation": "Each raw record stores two independent 32-bit key fingerprints plus a 32-bit value; the buffer matches the full 16384-byte tape plus 256-byte metadata budget.",
        "budget_bytes": raw_budget,
        "count_field_bytes": RAW_COUNT_BYTES,
        "entry_bytes": RAW_ENTRY_BYTES,
        "capacity": (raw_budget - RAW_COUNT_BYTES) // RAW_ENTRY_BYTES,
        "requires_per_entry_tags": True,
        "fixed_metadata_independent_of_M": False,
        "results_by_M": raw_rows,
        "metadata_only_equivalent_capacity": (METADATA_BYTES - RAW_COUNT_BYTES) // RAW_ENTRY_BYTES,
        "metadata_only_note": "A raw dual-key table confined to the 256-byte fixed metadata budget has capacity 20 entries and overflows from M=32 upward; the primary comparison therefore matches the total state footprint.",
    }

    return {
        "seed": SEED,
        "tape_bytes": TAPE_BYTES,
        "slots": NUM_SLOTS,
        "slot_bytes": SLOT_BYTES,
        "redundancy": REDUNDANCY,
        "metadata_budget_bytes": METADATA_BYTES,
        "metadata_header_bytes": HEADER_BYTES,
        "metadata_bloom_bytes": BLOOM_BYTES,
        "metadata_bloom_bits": BLOOM_BITS,
        "metadata_bloom_hashes": BLOOM_K,
        "per_key_tag_log_entries": 0,
        "write_index_log_entries": 0,
        "slot_encoding": "value32 | checksum32(key,value), XOR-combined into REDUNDANCY=3 tape slots per key",
        "address_rule": "three BLAKE2b-derived slot indices from the key, with linear probing on accidental index duplicate",
        "recovery_rule": "Bloom membership gate plus any slot whose key-value checksum matches; collisions invalidate a slot and reduce recall as M rises",
        "undo_basis": "caller-supplied original write list replayed by XOR; no per-key log is stored in memory metadata or object",
        "loan_baseline": "empty Bloom over seeded dirty tape; undo XORs the write list and resets fixed metadata to baseline",
        "tape_baseline_sha256": base_sha,
        "metadata_baseline_sha256": sha256_hex(base_meta),
        "metadata_budget_constant_across_M": metadata_sizes == [METADATA_BYTES],
        "results_by_M": rows,
        "raw_dual_key_baseline": raw_section,
    }


class RouterRefusal(Exception):
    def __init__(self, reason):
        self.reason = reason
        super().__init__(reason)


class RouterTape:
    def __init__(self, seed=SEED):
        self.seed = int(seed) & MASK64
        self.tape = seeded_dirty_tape(self.seed)

    def read_word(self, slot):
        offset = slot * SLOT_BYTES
        current = get_u64(self.tape, offset)
        return (current ^ splitmix64_at(self.seed, slot)) & MASK64

    def xor_word(self, slot, word):
        offset = slot * SLOT_BYTES
        current = get_u64(self.tape, offset)
        put_u64(self.tape, offset, current ^ (int(word) & MASK64))

    def sha256(self):
        return sha256_hex(self.tape)

    def equals_baseline(self):
        return bytes(self.tape) == bytes(seeded_dirty_tape(self.seed))


def write_record_digest(seq, key, value):
    hasher = hashlib.sha256()
    hasher.update(b"W37G-OP163-ROUTER-WRITE-V1")
    hasher.update(int(seq).to_bytes(4, "little"))
    hasher.update(bytes(key))
    hasher.update((int(value) & MASK64).to_bytes(8, "little"))
    return hasher.digest()[:8]


def router_slot_for_key(key):
    if not isinstance(key, (bytes, bytearray)):
        return None
    kb = bytes(key)
    if len(kb) != 8:
        return None
    if kb == ADDR_BIND_ALPHA:
        return 0
    if kb == ADDR_BIND_BETA:
        return 1
    if kb[:4] == b"STRM":
        index = int.from_bytes(kb[4:8], "big")
        if 0 <= index < ROUTER_STREAM_WRITES:
            return 2 + index
    return None


def build_router_packet():
    stream = SplitMixStream(SEED ^ 0x52544F5554455253)
    records = []
    records.append({"seq": 0, "key": ADDR_BIND_ALPHA, "value": TOKEN_ALPHA})
    records.append({"seq": 1, "key": ADDR_BIND_BETA, "value": TOKEN_BETA})
    for index in range(ROUTER_STREAM_WRITES):
        key = b"STRM" + index.to_bytes(4, "big")
        value = stream.next_u64()
        records.append({"seq": 2 + index, "key": key, "value": value})
    for rec in records:
        rec["digest"] = write_record_digest(rec["seq"], rec["key"], rec["value"])
    return {
        "packet_id": "W37G-OP163-ROUTER-PACKET-V1",
        "probe_queries": ["alpha", "beta"],
        "writes": records,
    }


def packet_fingerprint(packet):
    hasher = hashlib.sha256()
    hasher.update(packet["packet_id"].encode("ascii"))
    for query in packet["probe_queries"]:
        hasher.update(query.encode("ascii"))
        hasher.update(b"\x00")
    for rec in packet["writes"]:
        hasher.update(int(rec["seq"]).to_bytes(4, "little"))
        hasher.update(bytes(rec["key"]))
        hasher.update((int(rec["value"]) & MASK64).to_bytes(8, "little"))
        hasher.update(bytes(rec["digest"]))
    return hasher.hexdigest()


def compute_prefix_hashes(packet, seed=SEED):
    router = RouterTape(seed)
    hashes = [router.sha256()]
    for rec in packet["writes"]:
        slot = router_slot_for_key(rec["key"])
        if slot is None:
            raise ValueError("packet contains unresolvable key")
        router.xor_word(slot, rec["value"])
        hashes.append(router.sha256())
    return hashes


def validate_router_record(rec):
    key = rec.get("key")
    if not isinstance(key, (bytes, bytearray)):
        raise RouterRefusal("malformed_key")
    kb = bytes(key)
    slot = router_slot_for_key(kb)
    if slot is None:
        raise RouterRefusal("malformed_key")
    value = rec.get("value")
    if not isinstance(value, int) or value < 0 or value > MASK64:
        raise RouterRefusal("malformed_value")
    expected = write_record_digest(rec.get("seq", 0), kb, value)
    if rec.get("digest") != expected:
        raise RouterRefusal("corrupt_input_digest")
    return slot, kb


def read_live_binding_answers(router, live_order):
    return (router.read_word(live_order[0]), router.read_word(live_order[1]))


def router_successor(packet, commit_sha, answers):
    hasher = hashlib.sha256()
    hasher.update(b"W37G-OP163-ROUTER-SUCCESSOR-V1")
    hasher.update(packet["packet_id"].encode("ascii"))
    hasher.update(bytes.fromhex(commit_sha))
    hasher.update((answers[0] & MASK64).to_bytes(8, "little"))
    hasher.update((answers[1] & MASK64).to_bytes(8, "little"))
    return hasher.hexdigest()


def fmt_u64(value):
    return "0x%016x" % (int(value) & MASK64)


def fmt_answers(answers):
    if answers is None:
        return None
    return [fmt_u64(answers[0]), fmt_u64(answers[1])]


def update_answer_trace(hasher, checkpoint, write_seq, tape_sha, answers):
    hasher.update(int(checkpoint).to_bytes(4, "little"))
    hasher.update(int(write_seq).to_bytes(4, "little"))
    hasher.update(bytes.fromhex(tape_sha))
    hasher.update((answers[0] & MASK64).to_bytes(8, "little"))
    hasher.update((answers[1] & MASK64).to_bytes(8, "little"))


def behavior_signature(cert):
    observable = {
        "accepted": cert.get("accepted"),
        "refusal_reason": cert.get("refusal_reason"),
        "successor_executed": cert.get("successor_executed"),
        "successor_output_sha256": cert.get("successor_output_sha256"),
        "swap_applied": cert.get("swap_applied"),
        "swap_checkpoints": cert.get("swap_checkpoints"),
        "swap_reversal_rate": cert.get("swap_reversal_rate"),
        "final_query_answers": cert.get("final_query_answers"),
    }
    encoded = json.dumps(
        observable,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def run_router_route_a(packet, prefix_hashes, seed=SEED):
    router = RouterTape(seed)
    start_hash = router.sha256()
    packet_fp = packet_fingerprint(packet)
    applied = []
    refusal_reason = None
    checkpoints = 0
    trace = hashlib.sha256()
    first_cp = None
    last_cp = None
    final_answers = None
    successor_out = None
    successor_executed = False

    try:
        for index, rec in enumerate(packet["writes"]):
            slot, _key = validate_router_record(rec)
            router.xor_word(slot, rec["value"])
            applied.append((slot, rec["value"]))
            current_hash = router.sha256()
            if current_hash != prefix_hashes[index + 1]:
                raise RouterRefusal("commitment_digest_mismatch")
            if index >= 2:
                answers = read_live_binding_answers(router, (0, 1))
                if answers[0] == answers[1]:
                    raise RouterRefusal("binding_collision")
                checkpoints += 1
                update_answer_trace(trace, checkpoints, index, current_hash, answers)
                if first_cp is None:
                    first_cp = answers
                last_cp = answers
    except RouterRefusal as exc:
        refusal_reason = exc.reason

    if refusal_reason is None:
        commit_hash = router.sha256()
        final_answers = read_live_binding_answers(router, (0, 1))
        successor_out = router_successor(packet, commit_hash, final_answers)
        successor_executed = True
    else:
        commit_hash = router.sha256()

    rolled_back = 0
    for slot, value in reversed(applied):
        router.xor_word(slot, value)
        rolled_back += 1
    final_hash = router.sha256()
    restored_exact = router.equals_baseline()

    return {
        "route": "A_ordinary_completion",
        "packet_fingerprint": packet_fp,
        "start_tape_sha256": start_hash,
        "commit_tape_sha256": commit_hash,
        "accepted": refusal_reason is None,
        "refusal_reason": refusal_reason,
        "successor_executed": successor_executed,
        "successor_output_sha256": successor_out,
        "checkpoint_count": checkpoints,
        "checkpoint_trace_sha256": trace.hexdigest(),
        "first_checkpoint_answers": fmt_answers(first_cp),
        "last_checkpoint_answers": fmt_answers(last_cp),
        "final_query_answers": fmt_answers(final_answers),
        "swap_applied": False,
        "swap_armed_after_write_seq": None,
        "swap_checkpoints": 0,
        "swap_reversal_checks": 0,
        "swap_reversal_passed": 0,
        "swap_reversal_rate": None,
        "applied_writes": len(applied),
        "rolled_back_writes": rolled_back,
        "tape_restored_exact": restored_exact,
        "final_tape_sha256": final_hash,
    }


def run_router_route_b(packet, prefix_hashes, seed=SEED):
    router = RouterTape(seed)
    start_hash = router.sha256()
    packet_fp = packet_fingerprint(packet)
    live_order = (0, 1)
    swap_applied = False
    swap_armed_after = None
    applied = []
    refusal_reason = None
    checkpoints = 0
    reversal_checks = 0
    reversal_passed = 0
    trace = hashlib.sha256()
    first_cp = None
    last_cp = None
    final_answers = None
    normal_final = None
    successor_out = None
    successor_executed = False

    try:
        for index, rec in enumerate(packet["writes"]):
            slot, _key = validate_router_record(rec)
            router.xor_word(slot, rec["value"])
            applied.append((slot, rec["value"]))
            current_hash = router.sha256()
            if current_hash != prefix_hashes[index + 1]:
                raise RouterRefusal("commitment_digest_mismatch")
            if index == 1:
                live_order = (live_order[1], live_order[0])
                swap_applied = True
                swap_armed_after = index
            if index >= 2:
                normal_answers = read_live_binding_answers(router, (0, 1))
                actual_answers = read_live_binding_answers(router, live_order)
                expected_reversed = (normal_answers[1], normal_answers[0])
                reversal_checks += 1
                if actual_answers == expected_reversed and actual_answers != normal_answers:
                    reversal_passed += 1
                checkpoints += 1
                update_answer_trace(trace, checkpoints, index, current_hash, actual_answers)
                if first_cp is None:
                    first_cp = actual_answers
                last_cp = actual_answers
    except RouterRefusal as exc:
        refusal_reason = exc.reason

    if refusal_reason is None:
        commit_hash = router.sha256()
        normal_final = read_live_binding_answers(router, (0, 1))
        final_answers = read_live_binding_answers(router, live_order)
        successor_out = router_successor(packet, commit_hash, final_answers)
        successor_executed = True
    else:
        commit_hash = router.sha256()

    rolled_back = 0
    for slot, value in reversed(applied):
        router.xor_word(slot, value)
        rolled_back += 1
    live_order = (0, 1)
    final_hash = router.sha256()
    restored_exact = router.equals_baseline()
    reversal_rate = (reversal_passed / float(reversal_checks)) if reversal_checks else None

    return {
        "route": "B_live_binding_swap",
        "packet_fingerprint": packet_fp,
        "start_tape_sha256": start_hash,
        "commit_tape_sha256": commit_hash,
        "accepted": refusal_reason is None,
        "refusal_reason": refusal_reason,
        "successor_executed": successor_executed,
        "successor_output_sha256": successor_out,
        "checkpoint_count": checkpoints,
        "checkpoint_trace_sha256": trace.hexdigest(),
        "first_checkpoint_answers": fmt_answers(first_cp),
        "last_checkpoint_answers": fmt_answers(last_cp),
        "normal_final_query_answers": fmt_answers(normal_final),
        "final_query_answers": fmt_answers(final_answers),
        "swap_applied": swap_applied,
        "swap_armed_after_write_seq": swap_armed_after,
        "swap_checkpoints": checkpoints,
        "swap_reversal_checks": reversal_checks,
        "swap_reversal_passed": reversal_passed,
        "swap_reversal_rate": reversal_rate,
        "live_binding_order_restored": live_order == (0, 1),
        "applied_writes": len(applied),
        "rolled_back_writes": rolled_back,
        "tape_restored_exact": restored_exact,
        "final_tape_sha256": final_hash,
    }


def run_router_route_c_fault(packet, prefix_hashes, fault_class, seed=SEED):
    router = RouterTape(seed)
    start_hash = router.sha256()
    packet_fp = packet_fingerprint(packet)
    applied = []
    refusal_reason = None
    fault_injected = False
    flip_info = None
    successor_executed = False
    successor_invocations = 0
    successor_out = None
    accepted_before_refusal = 0

    try:
        for index, rec in enumerate(packet["writes"]):
            if fault_class == "corrupt_digest" and index == ROUTER_FAULT_INDEX:
                corrupted = dict(rec)
                digest_bytes = bytearray(corrupted["digest"])
                digest_bytes[0] ^= 0x01
                corrupted["digest"] = bytes(digest_bytes)
                fault_injected = True
                validate_router_record(corrupted)
                raise RouterRefusal("corrupt_digest_not_refused")
            if fault_class == "malformed_key" and index == ROUTER_FAULT_INDEX:
                malformed = dict(rec)
                malformed["key"] = b"BAD"
                fault_injected = True
                validate_router_record(malformed)
                raise RouterRefusal("malformed_key_not_refused")

            slot, _key = validate_router_record(rec)
            router.xor_word(slot, rec["value"])
            applied.append((slot, rec["value"]))
            accepted_before_refusal = len(applied)
            current_hash = router.sha256()
            if current_hash != prefix_hashes[index + 1]:
                raise RouterRefusal("commitment_digest_mismatch")

            if fault_class == "live_bit_flip" and index == ROUTER_FAULT_INDEX:
                router.tape[ROUTER_FLIP_OFFSET] ^= ROUTER_FLIP_MASK
                flip_info = (ROUTER_FLIP_OFFSET, ROUTER_FLIP_MASK)
                fault_injected = True
                if router.sha256() != prefix_hashes[index + 1]:
                    raise RouterRefusal("live_bit_flip_detected")
                raise RouterRefusal("live_bit_flip_not_detected")
    except RouterRefusal as exc:
        refusal_reason = exc.reason

    if refusal_reason is None:
        commit_hash = router.sha256()
        final_answers = read_live_binding_answers(router, (0, 1))
        successor_invocations += 1
        successor_out = router_successor(packet, commit_hash, final_answers)
        successor_executed = True
    else:
        commit_hash = router.sha256()

    rolled_back = 0
    for slot, value in reversed(applied):
        router.xor_word(slot, value)
        rolled_back += 1
    if flip_info is not None:
        flip_offset, flip_mask = flip_info
        router.tape[flip_offset] ^= flip_mask

    final_hash = router.sha256()
    restored_exact = router.equals_baseline()

    return {
        "route": "C_refused_write",
        "fault_class": fault_class,
        "packet_fingerprint": packet_fp,
        "start_tape_sha256": start_hash,
        "state_at_refusal_sha256": commit_hash,
        "fault_at_write_index": ROUTER_FAULT_INDEX,
        "fault_injected": fault_injected,
        "accepted": refusal_reason is None,
        "refusal_reason": refusal_reason,
        "successor_executed": successor_executed,
        "successor_invocations": successor_invocations,
        "successor_output_sha256": successor_out,
        "checkpoint_count": 0,
        "final_query_answers": None,
        "swap_applied": False,
        "swap_checkpoints": 0,
        "swap_reversal_rate": None,
        "applied_before_refusal": accepted_before_refusal,
        "rolled_back_writes": rolled_back,
        "flip_compensation_applied": flip_info is not None,
        "tape_restored_exact": restored_exact,
        "final_tape_sha256": final_hash,
    }


def build_route_c_certificate(fault_certs):
    final_hashes = sorted({cert["final_tape_sha256"] for cert in fault_certs})
    successor_outputs = [
        cert["successor_output_sha256"]
        for cert in fault_certs
        if cert["successor_output_sha256"] is not None
    ]
    reasons = [
        cert["refusal_reason"] if cert["refusal_reason"] is not None else "missing_refusal"
        for cert in fault_certs
    ]
    return {
        "route": "C_refused_write",
        "packet_fingerprint": fault_certs[0]["packet_fingerprint"],
        "accepted": any(cert["accepted"] for cert in fault_certs),
        "fault_classes": [cert["fault_class"] for cert in fault_certs],
        "fault_results": fault_certs,
        "refusal_reason": ",".join(reasons),
        "successor_executed": any(cert["successor_executed"] for cert in fault_certs),
        "successor_output_sha256": successor_outputs[0] if successor_outputs else None,
        "checkpoint_count": 0,
        "final_query_answers": None,
        "swap_applied": False,
        "swap_checkpoints": 0,
        "swap_reversal_rate": None,
        "tape_restored_exact": all(cert["tape_restored_exact"] for cert in fault_certs),
        "final_tape_sha256": final_hashes[0] if len(final_hashes) == 1 else ",".join(final_hashes),
    }


def run_router_suite(ledger):
    packet = build_router_packet()
    prefix_hashes = compute_prefix_hashes(packet)
    baseline_sha = prefix_hashes[0]
    packet_fp = packet_fingerprint(packet)
    total_writes = len(packet["writes"])

    ledger.check(total_writes == 2 + ROUTER_STREAM_WRITES, "router_packet_write_count")

    cert_a = run_router_route_a(packet, prefix_hashes)
    cert_b = run_router_route_b(packet, prefix_hashes)
    fault_certs = [
        run_router_route_c_fault(packet, prefix_hashes, fault_class)
        for fault_class in ROUTER_FAULT_CLASSES
    ]
    cert_c = build_route_c_certificate(fault_certs)

    expected_normal_answers = [fmt_u64(TOKEN_ALPHA), fmt_u64(TOKEN_BETA)]
    expected_swapped_answers = [fmt_u64(TOKEN_BETA), fmt_u64(TOKEN_ALPHA)]

    ledger.check(cert_a["packet_fingerprint"] == packet_fp, "router_A_same_packet")
    ledger.check(cert_b["packet_fingerprint"] == packet_fp, "router_B_same_packet")
    ledger.check(cert_c["packet_fingerprint"] == packet_fp, "router_C_same_packet")

    ledger.check(cert_a["accepted"] is True and cert_a["refusal_reason"] is None, "router_A_accepts")
    ledger.check(cert_a["successor_executed"] is True, "router_A_successor_runs")
    ledger.check(cert_a["successor_output_sha256"] is not None, "router_A_successor_output_present")
    ledger.check(cert_a["checkpoint_count"] == ROUTER_STREAM_WRITES, "router_A_checkpoint_count")
    ledger.check(cert_a["final_query_answers"] == expected_normal_answers, "router_A_normal_answers")
    ledger.check(cert_a["tape_restored_exact"] is True, "router_A_tape_restored")
    ledger.check(cert_a["final_tape_sha256"] == baseline_sha, "router_A_final_hash_baseline")
    ledger.check(
        cert_a["applied_writes"] == total_writes and cert_a["rolled_back_writes"] == total_writes,
        "router_A_rollback_complete",
    )

    ledger.check(cert_b["accepted"] is True and cert_b["refusal_reason"] is None, "router_B_accepts")
    ledger.check(cert_b["successor_executed"] is True, "router_B_successor_runs")
    ledger.check(cert_b["successor_output_sha256"] is not None, "router_B_successor_output_present")
    ledger.check(
        cert_b["successor_output_sha256"] != cert_a["successor_output_sha256"],
        "router_B_successor_output_differs_from_A",
    )
    ledger.check(cert_b["swap_applied"] is True, "router_B_swap_applied")
    ledger.check(cert_b["swap_checkpoints"] == ROUTER_STREAM_WRITES, "router_B_swap_checkpoint_count")
    ledger.check(cert_b["swap_reversal_checks"] == ROUTER_STREAM_WRITES, "router_B_reversal_check_count")
    ledger.check(cert_b["swap_reversal_passed"] == ROUTER_STREAM_WRITES, "router_B_reversal_all_passed")
    ledger.check(cert_b["swap_reversal_rate"] == 1.0, "router_B_reversal_rate_100pct")
    ledger.check(
        cert_b["normal_final_query_answers"] == expected_normal_answers,
        "router_B_normal_reference_answers",
    )
    ledger.check(cert_b["final_query_answers"] == expected_swapped_answers, "router_B_swapped_answers")
    ledger.check(
        cert_b["final_query_answers"] == list(reversed(expected_normal_answers)),
        "router_B_answers_reversed",
    )
    ledger.check(cert_b["tape_restored_exact"] is True, "router_B_tape_restored")
    ledger.check(cert_b["final_tape_sha256"] == baseline_sha, "router_B_final_hash_baseline")
    ledger.check(
        cert_b["applied_writes"] == total_writes and cert_b["rolled_back_writes"] == total_writes,
        "router_B_rollback_complete",
    )
    ledger.check(cert_b["live_binding_order_restored"] is True, "router_B_live_binding_order_restored")

    for fault_cert in fault_certs:
        fc = fault_cert["fault_class"]
        expected_reason = EXPECTED_FAULT_REASONS[fc]
        ledger.check(fault_cert["packet_fingerprint"] == packet_fp, "router_C_%s_same_packet" % fc)
        ledger.check(fault_cert["fault_injected"] is True, "router_C_%s_fault_injected" % fc)
        ledger.check(fault_cert["accepted"] is False, "router_C_%s_refused" % fc)
        ledger.check(fault_cert["refusal_reason"] == expected_reason, "router_C_%s_refusal_reason" % fc)
        ledger.check(fault_cert["successor_executed"] is False, "router_C_%s_successor_suppressed" % fc)
        ledger.check(
            fault_cert["successor_invocations"] == 0,
            "router_C_%s_successor_zero_invocations" % fc,
        )
        ledger.check(
            fault_cert["successor_output_sha256"] is None,
            "router_C_%s_no_successor_output" % fc,
        )
        ledger.check(
            fault_cert["rolled_back_writes"] == fault_cert["applied_before_refusal"],
            "router_C_%s_rollback_count" % fc,
        )
        ledger.check(
            fault_cert["applied_before_refusal"] > 0,
            "router_C_%s_had_prior_commits" % fc,
        )
        ledger.check(fault_cert["tape_restored_exact"] is True, "router_C_%s_tape_restored" % fc)
        ledger.check(
            fault_cert["final_tape_sha256"] == baseline_sha,
            "router_C_%s_final_hash_baseline" % fc,
        )
        if fc == "live_bit_flip":
            ledger.check(
                fault_cert["flip_compensation_applied"] is True,
                "router_C_live_bit_flip_compensated",
            )

    ledger.check(cert_c["accepted"] is False, "router_C_aggregate_refused")
    ledger.check(cert_c["successor_executed"] is False, "router_C_aggregate_successor_suppressed")
    ledger.check(cert_c["successor_output_sha256"] is None, "router_C_aggregate_no_successor_output")
    ledger.check(cert_c["tape_restored_exact"] is True, "router_C_aggregate_tape_restored")
    ledger.check(
        cert_c["final_tape_sha256"] == baseline_sha,
        "router_C_aggregate_final_hash_baseline",
    )

    route_final_hashes = {
        "A": cert_a["final_tape_sha256"],
        "B": cert_b["final_tape_sha256"],
        "C": cert_c["final_tape_sha256"],
    }
    unique_final_hashes = sorted(set(route_final_hashes.values()))
    ledger.check(
        unique_final_hashes == [baseline_sha],
        "router_all_three_routes_share_baseline_final_hash",
    )
    hash_only_candidates = []
    if len(unique_final_hashes) == 1:
        target = unique_final_hashes[0]
        hash_only_candidates = sorted(
            route for route, digest in route_final_hashes.items() if digest == target
        )
    ledger.check(
        hash_only_candidates == ["A", "B", "C"],
        "router_final_hash_alone_cannot_distinguish_routes",
    )

    sig_a = behavior_signature(cert_a)
    sig_b = behavior_signature(cert_b)
    sig_c = behavior_signature(cert_c)
    ledger.check(sig_a != sig_b, "router_cert_A_B_distinct")
    ledger.check(sig_a != sig_c, "router_cert_A_C_distinct")
    ledger.check(sig_b != sig_c, "router_cert_B_C_distinct")
    ledger.check(
        len({sig_a, sig_b, sig_c}) == 3,
        "router_three_certificates_pairwise_distinct",
    )

    neg_omit = RouterTape(SEED)
    first_rec = packet["writes"][0]
    first_slot = router_slot_for_key(first_rec["key"])
    neg_omit.xor_word(first_slot, first_rec["value"])
    neg_omit_hash = neg_omit.sha256()
    neg_omit_detected = neg_omit_hash != baseline_sha

    neg_flip = RouterTape(SEED)
    neg_flip.tape[ROUTER_FLIP_OFFSET] ^= ROUTER_FLIP_MASK
    neg_flip_hash = neg_flip.sha256()
    neg_flip_detected = neg_flip_hash != baseline_sha

    ledger.check(neg_omit_detected, "router_negative_omitted_rollback_detected")
    ledger.check(neg_flip_detected, "router_negative_single_byte_flip_detected")

    return {
        "packet": {
            "packet_id": packet["packet_id"],
            "packet_fingerprint": packet_fp,
            "write_count": total_writes,
            "binding_writes": 2,
            "stream_writes": ROUTER_STREAM_WRITES,
            "probe_queries": list(packet["probe_queries"]),
            "fault_index": ROUTER_FAULT_INDEX,
            "fault_classes": list(ROUTER_FAULT_CLASSES),
            "checkpoints_per_completed_route": ROUTER_STREAM_WRITES,
            "same_packet_fingerprint_all_routes": all(
                cert["packet_fingerprint"] == packet_fp
                for cert in [cert_a, cert_b, cert_c] + fault_certs
            ),
        },
        "baseline_tape_sha256": baseline_sha,
        "routes": {
            "A": cert_a,
            "B": cert_b,
            "C": cert_c,
        },
        "route_C_faults": fault_certs,
        "hash_only_ambiguity": {
            "final_hashes": route_final_hashes,
            "unique_final_hashes": unique_final_hashes,
            "final_hash_alone_route_candidates": hash_only_candidates,
            "final_hash_alone_distinguishes_routes": len(hash_only_candidates) == 1,
            "note": "All three routes end at the identical seeded-tape SHA-256; a final-hash-only observer receives one digest compatible with A, B, and C.",
        },
        "certificate_separation": {
            "signature_definition": "sha256 of canonical JSON of accepted, refusal_reason, successor_executed, successor_output_sha256, swap_applied, swap_checkpoints, swap_reversal_rate, final_query_answers",
            "A_signature": sig_a,
            "B_signature": sig_b,
            "C_signature": sig_c,
            "pairwise_distinct": len({sig_a, sig_b, sig_c}) == 3,
            "A_vs_B_distinct": sig_a != sig_b,
            "A_vs_C_distinct": sig_a != sig_c,
            "B_vs_C_distinct": sig_b != sig_c,
        },
        "negative_controls": {
            "omitted_rollback_sha256": neg_omit_hash,
            "omitted_rollback_detected": neg_omit_detected,
            "single_byte_flip_sha256": neg_flip_hash,
            "single_byte_flip_detected": neg_flip_detected,
        },
    }


def receipt_directory():
    return os.path.dirname(os.path.abspath(__file__))


def save_receipt(receipt):
    path = os.path.join(receipt_directory(), RECEIPT_NAME)
    with open(path, "w", encoding="ascii") as handle:
        json.dump(receipt, handle, indent=2, sort_keys=True, ensure_ascii=True)
        handle.write("\n")
    return path


def main():
    ledger = AssertionLedger()
    memory_section = run_unstructured_memory_suite(ledger)
    router_section = run_router_suite(ledger)

    memory_rows = memory_section["results_by_M"]
    all_memory_restored = all(
        row["restored_exact"] and row["metadata_restored_exact"]
        for row in memory_rows
    )
    routes = router_section["routes"]
    all_router_restored = all(
        routes[key]["tape_restored_exact"] for key in ("A", "B", "C")
    )
    all_router_final_baseline = all(
        routes[key]["final_tape_sha256"] == router_section["baseline_tape_sha256"]
        for key in ("A", "B", "C")
    )
    all_memory_neg = all(
        row["negative_controls"]["omitted_undo_detected"] and
        row["negative_controls"]["single_byte_corruption_detected"]
        for row in memory_rows
    )
    all_router_neg = (
        router_section["negative_controls"]["omitted_rollback_detected"] and
        router_section["negative_controls"]["single_byte_flip_detected"]
    )

    ledger.check(all_memory_restored, "global_memory_restorations_exact")
    ledger.check(all_router_restored, "global_router_restorations_exact")
    ledger.check(all_router_final_baseline, "global_router_final_hashes_baseline")
    ledger.check(all_memory_neg, "global_memory_negative_controls_detected")
    ledger.check(all_router_neg, "global_router_negative_controls_detected")

    catalytic_cycles = {
        "loop": "borrow -> disturb -> extract -> restore -> verify",
        "memory_main_loans": len(memory_rows),
        "memory_negative_control_loans": 2 * len(memory_rows),
        "router_main_runs": 2 + len(router_section["route_C_faults"]),
        "all_main_restorations_exact": all_memory_restored and all_router_restored,
        "all_negative_controls_detected": all_memory_neg and all_router_neg,
    }

    assertions = {
        "total": ledger.total,
        "passed": ledger.total - len(ledger.failed),
        "failed_count": len(ledger.failed),
        "failed": list(ledger.failed),
        "all_passed": len(ledger.failed) == 0,
    }

    receipt = {
        "schema": "compass_wave37g_op163_unstructured_router_results_v1",
        "module": os.path.basename(__file__),
        "seed": SEED,
        "status": "PASS" if assertions["all_passed"] else "FAIL",
        "catalytic_cycles": catalytic_cycles,
        "unstructured_memory": memory_section,
        "router": router_section,
        "assertions": assertions,
    }
    receipt_file = save_receipt(receipt)

    summary = {
        "status": receipt["status"],
        "module": receipt["module"],
        "receipt_file": os.path.basename(receipt_file),
        "tape_bytes": TAPE_BYTES,
        "metadata_budget_bytes": METADATA_BYTES,
        "memory_recall_by_M": {
            str(row["M"]): row["recall_rate"] for row in memory_rows
        },
        "memory_restored_all_M": all_memory_restored,
        "raw_dual_key_recall_by_M": {
            str(row["M"]): row["recall_rate"]
            for row in memory_section["raw_dual_key_baseline"]["results_by_M"]
        },
        "router_final_hash_all_routes_baseline": all_router_final_baseline,
        "router_final_hashes": router_section["hash_only_ambiguity"]["final_hashes"],
        "router_final_hash_alone_cannot_distinguish": (
            not router_section["hash_only_ambiguity"]["final_hash_alone_distinguishes_routes"]
        ),
        "router_B_swap_reversal_rate": routes["B"]["swap_reversal_rate"],
        "router_B_swap_checkpoints": routes["B"]["swap_checkpoints"],
        "router_C_fault_classes": router_section["packet"]["fault_classes"],
        "router_C_all_successors_suppressed": all(
            not cert["successor_executed"]
            for cert in router_section["route_C_faults"]
        ),
        "router_C_all_tapes_restored": all(
            cert["tape_restored_exact"]
            for cert in router_section["route_C_faults"]
        ),
        "router_certificates_pairwise_distinct": router_section["certificate_separation"]["pairwise_distinct"],
        "assertions_total": ledger.total,
        "assertions_failed_count": len(ledger.failed),
        "assertions_failed": list(ledger.failed),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if not ledger.failed else 1


if __name__ == "__main__":
    sys.exit(main())
