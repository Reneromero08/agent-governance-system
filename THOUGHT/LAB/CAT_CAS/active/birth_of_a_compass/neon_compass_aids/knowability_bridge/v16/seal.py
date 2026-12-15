"""Independently reconstruct the guarded N571 transcript and check a guest seal.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: verify every output byte while retaining guest results on the wire
BRANCH_STATUS: OPEN
CARRIER: catalytic_tape
GEOMETRY: 4096 occupied words with 4000 work words inside OP18
TAPE-NATIVE LOOP: recover and undo each solve, bind the ordered outputs and verify closure
REPRO: python -B -W error v16/check_seal.py with a verified reference
HARDWARE DEPENDENCY: none for the decoder
"""

import hashlib
import hmac
import json
import math
import struct

import numpy as np

MAGIC = b"CQS1"
RESULT = struct.Struct("<B8H32s")
PAYLOAD = 5984
PRIME = 65521
HEADER = struct.Struct("<8s4I32s2I")
ABC = hashlib.sha256(b"abc").hexdigest()
# Independent construction of the guest's 257 equally spaced Q15 samples.
COS, SIN = [tuple(round(32767*fn(i*math.tau/256)) for i in range(257))
            for fn in (math.cos, math.sin)]


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(data):
    return hashlib.sha256(data).digest()


def parse(packet):
    require(len(packet) >= HEADER.size, "Short packet")
    magic, version, op, flags, size, header, seed, reserved = HEADER.unpack_from(packet)
    require((magic, version, flags, reserved) == (b"HOLO140\0", 1, 1, 0)
            and len(packet) == HEADER.size+size, "Unexpected packet layout")
    body = memoryview(packet)[HEADER.size:]
    if op == 57:
        require(size == PAYLOAD, "Expected one N571 payload")
        return op, seed, header, [body]
    require(op == 18 and size >= 4, "Only native OP57 and homogeneous OP18 are supported")
    n, = struct.unpack_from("<I", body)
    require(1 <= n <= 16 and size == 4+n*(8+PAYLOAD), "Invalid group length")
    jobs = []
    for offset in range(4, size, 8+PAYLOAD):
        require(struct.unpack_from("<II", body, offset) == (57, PAYLOAD), "Wrong stage type or size")
        jobs.append(body[offset+8:offset+8+PAYLOAD])
    return op, seed, header, jobs


def tape_digests(seed):
    """Only hash the expected state. No list of 4096 Python integers is required."""
    s = seed
    buf = bytearray(256)
    h = hashlib.sha256()
    for start in range(0, 4096, 64):
        for i in range(64):
            s = (1664525*s+1013904223) & 0xffffffff
            struct.pack_into("<I", buf, 4*i, s)
        if start == 3968:
            mid = h.copy()
            mid.update(buf[:128])
        h.update(buf)
    return mid.digest(), h.digest()


def dispersion(angles):
    def component(table):
        total = 0
        for val in angles:
            rad = (val & 4095)*25736//4096
            i, frac = divmod((rad*10430//4096) & 65535, 256)
            total += ((256-frac)*table[i]+frac*table[i+1])//2048
        return total//8

    return max(0, 4096-math.isqrt(component(COS)**2+component(SIN)**2))


def verify_solution(payload, fault, solution):
    """Use the guest's actual witness. Independently prove uniqueness and all equations."""
    a = [list(struct.unpack_from("<8H", payload, 5792+16*r)) for r in range(8)]
    target = struct.unpack_from("<8H", payload, 5920)
    require(len(solution) == 8 and all(type(v) is int and 0 <= v < PRIME for v in solution),
            "Noncanonical field witness")
    failures = sum(row[fault] % PRIME != 0 for row in a) if fault < 8 else 0
    if fault < 8:
        fallback = [v % PRIME for v in struct.unpack_from("<8H", payload, 5936)]
        require(list(solution) == fallback, "Incorrect replacement witness")
    for row, rhs in zip(a, target, strict=True):
        require((sum(x*y for x,y in zip(row, solution, strict=True))-rhs) % PRIME == 0,
                "Witness does not satisfy the input")
    # Forward elimination only. This rejects a non-unique system even if a
    # malicious or broken producer happened to supply a valid solution.
    for j in range(8):
        pivot = next((k for k in range(j,8) if a[k][j] % PRIME), None)
        require(pivot is not None, "Singular system")
        a[j],a[pivot] = a[pivot],a[j]
        inv = pow(a[j][j], -1, PRIME)
        for k in range(j+1,8):
            c = a[k][j]*inv % PRIME
            if c:
                for i in range(j+1,8):
                    a[k][i] = (a[k][i]-c*a[j][i]) % PRIME
    return failures


def participation(w):
    gram = (w.T @ w)//4096
    num = int(gram.trace())**2
    den = int(np.sum(gram*gram))
    shift = max(0, num.bit_length()-24, den.bit_length()-32)
    return ((num >> shift)*256)//(den >> shift) if (den >> shift) else 0


def q12(x):
    return (x+2048)//4096


def fits(x):
    return int(x.min()) >= -2147483648 and int(x.max()) <= 2147483647


def row_bytes(row):
    return row.astype("<i4").tobytes()


def mask(rows, other):
    return sum(1 << i for i in range(4) if not np.array_equal(rows[i], other[i]))


def probes(payload):
    """Compute both unguarded traces, independent rows and selected feedback."""
    def matrix(offset, n, m):
        return np.frombuffer(payload, "<i2", n*m, offset=offset).reshape(n,m).astype(np.int64)

    w, full = matrix(16,32,32), matrix(2064,32,32)
    a, b, x = matrix(4112,6,32), matrix(4496,32,6), matrix(4880,4,32)
    changed = a.copy()
    changed[0,0] ^= 64

    def factor(src, perturb=False):
        return q12(q12(src @ (changed if perturb else a).T) @ b.T)

    dense = q12(x @ w.T)
    projected, flipped = factor(x), factor(x, True)
    require(fits(dense) and fits(projected) and fits(flipped), "Independent projection overflow")
    altered = projected.copy()
    altered[0] = flipped[0]

    def trace(left, right):
        return dict(valid=True, changed_mask=mask(left, right),
                    step_sha256=[[digest(row_bytes(y)).hex() for y in arm] for arm in (left, right)])

    arms = []
    for first in (projected[0], flipped[0]):
        arm = [first]
        while len(arm) < 4:
            y = factor(arm[-1])
            if not fits(y):
                break
            arm.append(y)
        arms.append(arm)
    feedback = (trace(*arms) if all(len(arm)==4 for arm in arms)
                else dict(valid=False, reason="feedback_range"))

    # Factor and dense inputs are the same previously selected row. An
    # accepted factor row equals the dense row at every coordinate.
    src = x[0]
    proposals, selected = [], []
    for _ in range(4):
        proposal, exact = factor(src), q12(w @ src)
        require(fits(proposal) and fits(exact), "Guarded projection overflow")
        proposals.append(row_bytes(proposal))
        selected.append(row_bytes(exact))
        src = exact
    guard = dict(dense_steps=4, factored_steps=4,
                 dense_fallback_mask=sum((p != y) << i for i,(p,y) in enumerate(zip(proposals, selected))),
                 factored_step_sha256=[digest(row).hex() for row in proposals],
                 selected_step_sha256=[digest(row).hex() for row in selected],
                 selected_sha256=digest(b"".join(selected)).hex())
    error = q12(b @ a)-w
    independent = mask(projected, dense)
    checks = dict(rounded_weight_sse_q24=int(np.sum(error**2)), weight_energy_q24=int(np.sum(w**2)),
                  max_weight_error_q12=int(np.abs(error).max()), rounded_weights_exact=not error.any(),
                  probe_outputs_exact=independent==0, dense_fallback_mask=independent,
                  unguarded_sha256=digest(row_bytes(projected)).hex(),
                  selected_sha256=digest(row_bytes(dense)).hex())
    causal = dict(independent_inputs=True, steps_same_tape=4,
                  max_dense_err_q12=int(np.abs(projected-dense).max()),
                  single_limb_kill_steps_changed=mask(projected, flipped).bit_count())
    rank, = struct.unpack_from("<I", payload, 4)
    teacher = matrix(5136,1,32)[0]
    pv, pu = matrix(5200,4,32), matrix(5456,4,32)
    scales = np.frombuffer(payload, "<i4", 4, offset=5712).astype(np.int64)
    coeff = q12(q12(pv @ x[0])*scales)
    patched = projected[0]+q12(coeff[:,None]*pu)[:rank].sum(axis=0)
    patch = dict(rank_k=rank, l1_before=int(np.abs(projected[0]-teacher).sum()),
                 l1_after=int(np.abs(patched-teacher).sum()), base_weights_unchanged=True)
    low_q8, full_q8 = participation(w), participation(full)
    dpr = dict(diagnostic_only=True, low_rank_dpr_q8=low_q8, full_rank_dpr_q8=full_q8,
               low_at_or_below_cutoff=low_q8<=1536, full_above_cutoff=full_q8>1536)
    return dict(guarded_feedback=guard, factored_causal=causal, factor_check=checks,
                first_step_flip=dict(feedback=feedback, independent=trace(projected, altered)),
                hayden_preskill_patch=patch, dpr_kernel_recomputed=dpr)


def leaf(payload, envelope, result):
    magic, rank, threshold, fault = struct.unpack_from("<4I", payload)
    require(magic==0x3137354E and 1 <= rank <= 4 and threshold <= 4096
            and (fault < 8 or fault == 255), "Invalid OP57 input")
    require(digest(payload[16:2064]) == payload[-32:], "Wrong base commitment")
    fallback, *solution, sequence = result
    failed = verify_solution(payload, fault, solution)
    derived = probes(payload)
    guard, causal = derived["guarded_feedback"], derived["factored_causal"]
    require(fallback == guard["dense_fallback_mask"] and sequence.hex() == guard["selected_sha256"],
            "Guest feedback decision disagrees")
    clean, damaged = [dispersion(struct.unpack_from("<8H", payload, off)) for off in (5728,5744)]
    draft, target = [struct.unpack_from("<4I", payload, off) for off in (5760,5776)]
    prefix = next((i for i in range(4) if draft[i] != target[i]),4)
    dpr = derived["dpr_kernel_recomputed"]
    summary = struct.pack("<16I", causal["max_dense_err_q12"], causal["single_limb_kill_steps_changed"],
                          derived["hayden_preskill_patch"]["l1_after"] & 0xffffffff,
                          dpr["low_rank_dpr_q8"], dpr["full_rank_dpr_q8"], prefix, 8-failed, failed, *solution)
    return dict(opcode=57, op_name="HOLO_FACTORED_NEURAL_PATCH", hardened_v151=True,
                mb_magic_ok=True, **envelope, tape_restored_exact=True, dirty_cells_used=44,
                semantic_sha256=digest(summary).hex(), diagnostic_tape_change_detected=True,
                **derived,
                plv_sentinel=dict(disp_clean_q12=clean, disp_corrupt_q12=damaged,
                                  clean_kept_compressed=clean<threshold, corrupt_triggered_fallback=damaged>=threshold),
                mtp_partial_rollback=dict(accepted_prefix=prefix, prefix_sha_exact=True),
                primon_receiver_solve=dict(solved=True, verified_rows=8-failed, fallback_rows=failed,
                                            fallback_applied=bool(failed), final_verified_rows=8,
                                            solution=solution, p0=solution[0]))


def frame(record, stage=False):
    name = b"STAGE_JSON" if stage else b"QEMU_JSON"
    return name+b"_BEGIN\n"+json.dumps(record,separators=(",",":")).encode("ascii")+b"\n"+name+b"_END\n"


def decode(packet, wire):
    """Return canonical bytes only when every guest result and the full seal match."""
    op,seed,header,jobs = parse(packet)
    n = len(jobs)
    require(len(wire) == 36+n*RESULT.size and wire[:4]==MAGIC, "Invalid sealed frame")
    work, full = tape_digests(seed)

    def envelope(size, tape):
        return dict(sha_abc=ABC, initrd_bytes=len(packet), initrd_sha256=packet_hash,
                    holo_json_sha256=header.hex(), tape_bytes=size,
                    sha_tape_before=tape.hex(), sha_tape_after=tape.hex())

    packet_hash = digest(packet).hex()
    inner = envelope(16000,work) if op==18 else envelope(16384,full)
    out = bytearray()
    chain = full
    for i, payload in enumerate(jobs):
        values = RESULT.unpack_from(wire,4+i*RESULT.size)
        msg = leaf(payload, inner, values)
        out.extend(frame(msg, op==18))
        chain = digest(chain + struct.pack("<II",i,57)+work+bytes(32))
    if op==18:
        outer = dict(opcode=18, op_name="HOLO_SELF_STEERING_MULTI_STAGE_PIPELINE", mb_magic_ok=True,
                     abi_version=11, preflight_ok=True, **envelope(16384, full), sha_work_before=work.hex(),
                     tape_restored_exact=True, n_stages=n, stages_ok=n, stages_restored=n,
                     leaf_refused=False, completed=True, stopped_on_dirty_stage=False, bus_mask_violation=False,
                     bus_physically_live_in_ram=False, bus_steered_consumers=0, final_bus=[0]*8,
                     stage_bus_snapshots=[[0]*8 for _ in jobs], stage_opcodes=[57]*n,
                     in_guest_chain_sha256=chain.hex())
        out.extend(frame(outer))
    require(hmac.compare_digest(digest(out),wire[-32:]), "Guest transcript mismatch")
    return bytes(out)


def wire_from_transcript(packet, raw):
    """Read only the fields carried by the compact frame, never fill in a missing one.

    This is an offline wire model. Its commitment covers *the captured bytes*.
    It is also the strict validation path for an uncompressed guest response.
    """
    op,_,_,jobs = parse(packet)
    token = b"STAGE_JSON" if op == 18 else b"QEMU_JSON"
    tag, end = token+b"_BEGIN\n", b"\n"+token+b"_END\n"
    output = bytearray(MAGIC)
    pos = 0
    for _ in jobs:
        require(raw.startswith(tag, pos), "Missing N571 frame")
        pos += len(tag)
        stop = raw.find(end, pos)
        require(stop >= pos, "Truncated N571 frame")
        msg = json.loads(raw[pos:stop])
        require(type(msg) is dict and msg.get("opcode")==57 and "guarded_feedback" in msg,
                "Missing guarded OP57 result")
        try:
            guard = msg["guarded_feedback"]
            row = RESULT.pack(guard["dense_fallback_mask"], *msg["primon_receiver_solve"]["solution"],
                              bytes.fromhex(guard["selected_sha256"]))
        except (KeyError, TypeError, ValueError, struct.error) as exc:
            raise ValueError("Invalid guest result") from exc
        output.extend(row)
        pos = stop+len(end)
    output.extend(digest(raw))
    return bytes(output)


def verify_raw(packet, raw):
    """Check original full-text mode with the same independent byte oracle."""
    require(decode(packet, wire_from_transcript(packet, raw)) == raw, "Unexpected transcript bytes")
