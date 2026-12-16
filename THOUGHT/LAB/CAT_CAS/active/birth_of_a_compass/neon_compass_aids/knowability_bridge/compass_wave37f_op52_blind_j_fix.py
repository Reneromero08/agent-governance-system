"""
FRAME: bridge
CONSTRUCTION INPUTS: Deterministic synthetic task data, public training pairs, unlabeled public donor anchors, fixed seeds, and readout noise scales 0.08, 0.25, and 0.45.
VERIFICATION INPUTS: Fresh held-out labels, matched coefficient-parity checks, known-direction refutation replay, unaligned and scrambled donor controls, SHA-256 catalytic tape restoration, and paired-omission and dirty-first-step negative kills.
CARRIER: catalytic_tape
GEOMETRY: A seeded 16 KiB bytearray tape with 16-byte loan headers, masked payload disturbance, exact byte backup restoration, and SHA-256 verification.
TAPE-NATIVE LOOP: borrow -> disturb -> extract -> restore -> verify
REPRO: python3 -B -W error active/birth_of_a_compass/neon_compass_aids/knowability_bridge/compass_wave37f_op52_blind_j_fix.py
HARDWARE DEPENDENCY: none
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: OP52 leak-free blind J-space versus linear ridge benchmark with noise-artifact refutation and third-donor alignment controls.
BRANCH_STATUS: OPEN
OFF_MOONSHOT: Synthetic pure-stdlib diagnostic only; no claim of trained-model parity, external benchmark state, or autonomous capability.
"""

import hashlib
import json
import math
import os
import random
import struct


DIM = 12
PARAM_COUNT = DIM + 1
J_GAMMA = 1.0
RIDGE_LAMBDA = 1.0
TRAIN_SAMPLES = 640
TEST_SAMPLES = 768
TRAIN_SEEDS = (3701, 3702, 3703)
NOISE_DRAWS = 12
DONOR_ANCHORS = 512
DONOR_ALIGN_LAMBDA = 1e-3
DONOR_DATASET_SEED = TRAIN_SEEDS[0]
ARMS = ("j_space", "linear")
TASKS = ("linear_sign", "curved_bilinear")

REGIMES = (
    {"name": "matched_0.08_0.08", "j_space_sigma": 0.08, "linear_sigma": 0.08},
    {"name": "matched_0.25_0.25", "j_space_sigma": 0.25, "linear_sigma": 0.25},
    {"name": "matched_0.45_0.45", "j_space_sigma": 0.45, "linear_sigma": 0.45},
    {"name": "swapped_0.45_0.08", "j_space_sigma": 0.45, "linear_sigma": 0.08},
)


class TapeIntegrityError(RuntimeError):
    pass


class TapeRestoreError(RuntimeError):
    pass


def seed_from_label(label):
    digest = hashlib.sha256(label.encode("ascii")).digest()
    return int.from_bytes(digest[:8], "big")


def normal_vector(rng, size):
    return [rng.gauss(0.0, 1.0) for _ in range(size)]


def dot_product(a, b):
    total = 0.0
    for i in range(len(a)):
        total += a[i] * b[i]
    return total


def vector_norm(vec):
    return math.sqrt(dot_product(vec, vec))


def normalize_vector(vec):
    nv = vector_norm(vec)
    if nv <= 1e-15:
        raise ValueError("cannot normalize zero vector")
    return [value / nv for value in vec]


def round6(value):
    return round(float(value), 6)


def winner_name(j_score, linear_score, tie_tol=1e-9):
    diff = float(j_score) - float(linear_score)
    if abs(diff) <= tie_tol:
        return "tie"
    if diff > 0.0:
        return "j_space"
    return "linear"


def solve_linear_system(matrix, rhs):
    n = len(rhs)
    work = [row[:] for row in matrix]
    values = [float(item) for item in rhs]
    for col in range(n):
        pivot = col
        pivot_abs = abs(work[col][col])
        for row in range(col + 1, n):
            candidate = abs(work[row][col])
            if candidate > pivot_abs:
                pivot_abs = candidate
                pivot = row
        if pivot_abs < 1e-14:
            raise ValueError("singular linear system at column %d" % col)
        if pivot != col:
            work[col], work[pivot] = work[pivot], work[col]
            values[col], values[pivot] = values[pivot], values[col]
        pivot_value = work[col][col]
        for row in range(col + 1, n):
            factor = work[row][col] / pivot_value
            if factor == 0.0:
                continue
            work[row][col] = 0.0
            for c in range(col + 1, n):
                work[row][c] -= factor * work[col][c]
            values[row] -= factor * values[col]
    solution = [0.0] * n
    for row in range(n - 1, -1, -1):
        value = values[row]
        for c in range(row + 1, n):
            value -= work[row][c] * solution[c]
        solution[row] = value / work[row][row]
    return solution


def solve_linear_system_multi(matrix, rhs_matrix):
    n = len(matrix)
    m = len(rhs_matrix[0])
    work = [row[:] for row in matrix]
    values = [row[:] for row in rhs_matrix]
    for col in range(n):
        pivot = col
        pivot_abs = abs(work[col][col])
        for row in range(col + 1, n):
            candidate = abs(work[row][col])
            if candidate > pivot_abs:
                pivot_abs = candidate
                pivot = row
        if pivot_abs < 1e-14:
            raise ValueError("singular multi-RHS system at column %d" % col)
        if pivot != col:
            work[col], work[pivot] = work[pivot], work[col]
            values[col], values[pivot] = values[pivot], values[col]
        pivot_value = work[col][col]
        for row in range(col + 1, n):
            factor = work[row][col] / pivot_value
            if factor == 0.0:
                continue
            work[row][col] = 0.0
            for c in range(col + 1, n):
                work[row][c] -= factor * work[col][c]
            for k in range(m):
                values[row][k] -= factor * values[col][k]
    solution = [[0.0] * m for _ in range(n)]
    for row in range(n - 1, -1, -1):
        for k in range(m):
            value = values[row][k]
            for c in range(row + 1, n):
                value -= work[row][c] * solution[c][k]
            solution[row][k] = value / work[row][row]
    return solution


def feature_map(x, arm):
    if arm == "linear":
        return list(x)
    if arm == "j_space":
        n = len(x)
        features = []
        for i in range(n):
            j = (i + 1) % n
            features.append(x[i] + J_GAMMA * x[i] * x[j])
        return features
    raise ValueError("unknown arm: %s" % arm)


def fit_readout(arm, examples_x, examples_y, ridge_lambda):
    n = len(examples_x)
    if n == 0 or n != len(examples_y):
        raise ValueError("fit_readout requires matching nonempty examples")
    phi_rows = [feature_map(x, arm) for x in examples_x]
    for row in phi_rows:
        if len(row) != DIM:
            raise ValueError("feature dimension mismatch")
    means = []
    stds = []
    for j in range(DIM):
        mean_j = sum(row[j] for row in phi_rows) / float(n)
        variance = sum((row[j] - mean_j) * (row[j] - mean_j) for row in phi_rows) / float(n)
        std_j = math.sqrt(variance)
        means.append(mean_j)
        stds.append(std_j if std_j > 1e-12 else 1.0)
    p = PARAM_COUNT
    normal_a = [[0.0] * p for _ in range(p)]
    normal_b = [0.0] * p
    for row, label in zip(phi_rows, examples_y):
        z = [(row[j] - means[j]) / stds[j] for j in range(DIM)]
        z.append(1.0)
        label_value = float(label)
        for j in range(p):
            zj = z[j]
            for k in range(j, p):
                normal_a[j][k] += zj * z[k]
            normal_b[j] += zj * label_value
    for j in range(p):
        for k in range(j + 1, p):
            normal_a[k][j] = normal_a[j][k]
    for j in range(DIM):
        normal_a[j][j] += ridge_lambda
    solution = solve_linear_system(normal_a, normal_b)
    weights = solution[:DIM]
    bias = solution[DIM]
    return {
        "arm": arm,
        "weights": weights,
        "bias": bias,
        "feature_means": means,
        "feature_stds": stds,
        "parameter_count": p,
        "ridge_lambda": ridge_lambda,
        "train_digest": split_digest(examples_x, examples_y),
    }


def model_direction(model):
    weights = model["weights"]
    scale = vector_norm(weights)
    if scale <= 1e-15:
        return [0.0] * len(weights), 0.0
    return [value / scale for value in weights], scale


def standardized_feature_rows(model, input_x):
    arm = model["arm"]
    means = model["feature_means"]
    stds = model["feature_stds"]
    rows = []
    for x in input_x:
        phi = feature_map(x, arm)
        rows.append([(phi[j] - means[j]) / stds[j] for j in range(DIM)])
    return rows


def readout_noise_vector(task, dataset_seed, draw_index):
    label = "W37F|readout_noise|%s|%d|draw=%d" % (task, dataset_seed, draw_index)
    rng = random.Random(seed_from_label(label))
    return normal_vector(rng, DIM)


def evaluate_model_with_noise(model, input_x, labels, sigma, noise_draws, task, dataset_seed):
    n = len(input_x)
    if n == 0 or n != len(labels):
        raise ValueError("evaluation inputs and labels must be nonempty and equal length")
    z_rows = standardized_feature_rows(model, input_x)
    unit_weights, weight_scale = model_direction(model)
    bias = model["bias"]
    accuracies = []
    for draw in range(noise_draws):
        if sigma == 0.0:
            noise = [0.0] * DIM
        else:
            noise = readout_noise_vector(task, dataset_seed, draw)
        coeffs = [weight_scale * (unit_weights[j] + sigma * noise[j]) for j in range(DIM)]
        correct = 0
        for idx in range(n):
            zrow = z_rows[idx]
            score = bias
            for j in range(DIM):
                score += coeffs[j] * zrow[j]
            prediction = 1 if score >= 0.0 else -1
            if prediction == labels[idx]:
                correct += 1
        accuracies.append(correct / float(n))
    mean_acc = sum(accuracies) / float(len(accuracies))
    variance = sum((value - mean_acc) * (value - mean_acc) for value in accuracies) / float(len(accuracies))
    return {
        "mean": round6(mean_acc),
        "std": round6(math.sqrt(variance)),
        "min": round6(min(accuracies)),
        "max": round6(max(accuracies)),
        "noise_draws": int(noise_draws),
        "sigma": float(sigma),
        "n_test": int(n),
    }


def aggregate_seed_results(per_seed_results):
    seed_means = [item["accuracy"]["mean"] for item in per_seed_results]
    mean_value = sum(seed_means) / float(len(seed_means))
    variance = sum((value - mean_value) * (value - mean_value) for value in seed_means) / float(len(seed_means))
    return {
        "accuracy_mean": round6(mean_value),
        "accuracy_seed_std": round6(math.sqrt(variance)),
        "seed_count": len(seed_means),
        "per_seed": per_seed_results,
    }


def split_digest(examples_x, examples_y):
    hasher = hashlib.sha256()
    for x, y in zip(examples_x, examples_y):
        hasher.update(struct.pack(">i", int(y)))
        for value in x:
            hasher.update(struct.pack(">d", float(value)))
    return hasher.hexdigest()


def rows_digest(rows):
    hasher = hashlib.sha256()
    for row in rows:
        for value in row:
            hasher.update(struct.pack(">d", float(value)))
    return hasher.hexdigest()


def model_digest(model):
    payload = {
        "arm": model["arm"],
        "bias": model["bias"],
        "feature_means": model["feature_means"],
        "feature_stds": model["feature_stds"],
        "parameter_count": model["parameter_count"],
        "ridge_lambda": model["ridge_lambda"],
        "weights": model["weights"],
    }
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def generate_task_data(task, dataset_seed, n_train, n_test):
    param_rng = random.Random(seed_from_label("W37F|param|%s|%d" % (task, dataset_seed)))
    if task == "linear_sign":
        oracle_direction = normalize_vector(normal_vector(param_rng, DIM))

        def label_fn(x):
            return 1 if dot_product(oracle_direction, x) >= 0.0 else -1

    elif task == "curved_bilinear":
        signs = [1.0] * (DIM // 2) + [-1.0] * (DIM - DIM // 2)
        param_rng.shuffle(signs)

        def label_fn(x):
            total = 0.0
            for i in range(DIM):
                total += signs[i] * x[i] * x[(i + 1) % DIM]
            return 1 if total >= 0.0 else -1

    else:
        raise ValueError("unknown task: %s" % task)

    def draw_split(split_name, count):
        rng = random.Random(seed_from_label("W37F|data|%s|%d|%s" % (task, dataset_seed, split_name)))
        xs = []
        ys = []
        for _ in range(count):
            x = normal_vector(rng, DIM)
            xs.append(x)
            ys.append(label_fn(x))
        return xs, ys

    train_x, train_y = draw_split("train", n_train)
    test_x, test_y = draw_split("heldout_fresh", n_test)
    return {
        "task": task,
        "dataset_seed": dataset_seed,
        "train_x": train_x,
        "train_y": train_y,
        "test_x": test_x,
        "test_y": test_y,
        "n_train": n_train,
        "n_test": n_test,
        "train_digest": split_digest(train_x, train_y),
        "test_digest": split_digest(test_x, test_y),
        "oracle_returned": False,
    }


def neo_reported_refutation():
    specs = (
        ("asymmetric_0.08_0.45", 0.08, 0.45, 32, 24),
        ("matched_0.08_0.08", 0.08, 0.08, 32, 31),
        ("matched_0.45_0.45", 0.45, 0.45, 26, 24),
        ("swapped_0.45_0.08", 0.45, 0.08, 26, 31),
        ("zero_0.0_0.0", 0.0, 0.0, 32, 32),
    )
    rows = []
    for name, j_scale, linear_scale, j_correct, linear_correct in specs:
        rows.append({
            "regime": name,
            "j_space_scale": j_scale,
            "linear_scale": linear_scale,
            "j_space_correct": j_correct,
            "linear_correct": linear_correct,
            "gap_j_minus_linear": j_correct - linear_correct,
            "winner": winner_name(j_correct, linear_correct),
        })
    return {
        "source": "NEO-20261215133750 supplied replay table",
        "scale_slot_order": ["j_space_scale_slot", "linear_scale_slot"],
        "arm_mapping_note": "The task framing maps first scale to J-space and second to fixed-linear; the supplied snippet does not independently label the rows.",
        "rows": rows,
    }


def local_known_w_refutation():
    d = 32
    n_items = 32
    rng = random.Random(seed_from_label("W37F|NEO_OP52_LOCAL_KNOWN_W|V1"))
    w = normalize_vector(normal_vector(rng, d))

    def orthogonal_noise(target_norm):
        while True:
            raw = normal_vector(rng, d)
            projection = dot_product(raw, w)
            orth = [raw[i] - projection * w[i] for i in range(d)]
            nv = vector_norm(orth)
            if nv > 1e-9:
                return [value / nv * target_norm for value in orth]

    z0 = orthogonal_noise(4.2)
    z1 = orthogonal_noise(5.7)
    xs = []
    labels = []
    for _ in range(n_items):
        label = 1 if rng.random() > 0.5 else -1
        noise = normal_vector(rng, d)
        x = [label * 0.55 * w[i] + 0.35 * noise[i] for i in range(d)]
        xs.append(x)
        labels.append(label)

    def quantize(vec):
        result = []
        for value in vec:
            q_value = int(round(value * 4096.0))
            if q_value > 30000:
                q_value = 30000
            if q_value < -30000:
                q_value = -30000
            result.append(q_value)
        return result

    quantized_x = [quantize(x) for x in xs]

    def accuracy(sigma, z_row):
        direction = [w[i] + sigma * z_row[i] for i in range(d)]
        qv = quantize(direction)
        correct = 0
        for qx, label in zip(quantized_x, labels):
            dot = 0
            for i in range(d):
                dot += qv[i] * qx[i]
            score = (dot + 2048) >> 12
            prediction = 1 if score >= 0 else -1
            if prediction == label:
                correct += 1
        return correct

    cases = (
        ("asymmetric_0.08_0.45", 0.08, 0.45),
        ("matched_0.08_0.08", 0.08, 0.08),
        ("matched_0.45_0.45", 0.45, 0.45),
        ("swapped_0.45_0.08", 0.45, 0.08),
        ("zero_0.0_0.0", 0.0, 0.0),
    )
    rows = []
    for name, s0, s1 in cases:
        c0 = accuracy(s0, z0)
        c1 = accuracy(s1, z1)
        rows.append({
            "regime": name,
            "j_space_scale": s0,
            "linear_scale": s1,
            "j_space_correct": c0,
            "linear_correct": c1,
            "gap_j_minus_linear": c0 - c1,
            "winner": winner_name(c0, c1),
        })
    return {
        "fixture": {
            "dimension": d,
            "items": n_items,
            "known_w_supplied_to_replay_only": True,
            "w_norm": round6(vector_norm(w)),
            "noise_row_norms": [4.2, 5.7],
            "fixed_point_scale": 4096,
            "clip": [-30000, 30000],
            "score_rule": "(q(v) dot q(x) + 2048) >> 12; predict +1 when score >= 0 else -1",
            "rng": "stdlib random.Random with deterministic SHA-256 seed label",
        },
        "rows": rows,
    }


class CatalyticTape:
    MAGIC = b"W37FLN01"
    HEADER = 16

    def __init__(self, size, seed_label):
        self.size = size
        self.seed_label = seed_label
        chunks = []
        counter = 0
        total = 0
        seed_bytes = seed_label.encode("ascii")
        while total < size:
            block = hashlib.sha256(seed_bytes + b"|" + struct.pack(">I", counter)).digest()
            chunks.append(block)
            total += len(block)
            counter += 1
        blob = b"".join(chunks)[:size]
        self.data = bytearray(blob)
        self.initial_sha256 = self.sha256()
        self.loan_seq = 0
        self.attempts = 0
        self.completed_loans = 0
        self.fault_attempts = 0
        self.active_loans = set()
        self.receipts = []
        self.all_restores_verified = True

    def sha256(self):
        return hashlib.sha256(self.data).hexdigest()

    def run_cycle(self, spec, eval_fn, fault=None):
        self.loan_seq += 1
        self.attempts += 1
        if fault is not None:
            self.fault_attempts += 1
        loan_id = self.loan_seq
        payload = json.dumps(spec, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")
        if len(payload) + self.HEADER > 384:
            raise ValueError("spec payload exceeds catalytic tape loan slot")
        before_bytes = bytes(self.data)
        before_sha = hashlib.sha256(before_bytes).hexdigest()
        max_start = self.size - 512
        start = 128 + ((loan_id * 977 + 41) % max_start)
        span = self.HEADER + len(payload)
        backup = bytes(self.data[start:start + span])
        self.active_loans.add(loan_id)
        restored_ok = False
        disturbed_sha = ""
        try:
            # BORROW
            header = self.MAGIC + struct.pack(">II", loan_id, len(payload))
            self.data[start:start + self.HEADER] = header
            # DISTURB
            mask = hashlib.shake_256(("W37F|disturb|%d" % loan_id).encode("ascii")).digest(len(payload))
            for i in range(len(payload)):
                self.data[start + self.HEADER + i] = payload[i] ^ mask[i]
            disturbed_sha = hashlib.sha256(self.data).hexdigest()
            if disturbed_sha == before_sha:
                raise TapeIntegrityError("disturb step did not mutate tape")
            if fault == "dirty_first_step":
                self.data[start + self.HEADER] ^= 0x80
            if fault == "paired_omission":
                self.data[start + self.HEADER + len(payload) - 1] ^= 0x01
            # EXTRACT
            got_header = bytes(self.data[start:start + self.HEADER])
            if got_header[:8] != self.MAGIC:
                raise TapeIntegrityError("loan header magic mismatch")
            got_id, got_len = struct.unpack(">II", got_header[8:16])
            if got_id != loan_id or got_len != len(payload):
                raise TapeIntegrityError("loan header metadata mismatch")
            got_mask = hashlib.shake_256(("W37F|disturb|%d" % loan_id).encode("ascii")).digest(len(payload))
            extracted = bytearray(len(payload))
            for i in range(len(payload)):
                extracted[i] = self.data[start + self.HEADER + i] ^ got_mask[i]
            if bytes(extracted) != payload:
                raise TapeIntegrityError("extracted payload mismatch")
            decoded = json.loads(extracted.decode("ascii"))
            if decoded != spec:
                raise TapeIntegrityError("decoded spec mismatch")
            result = eval_fn(decoded)
            result_json = json.dumps(result, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
            if fault == "restore_omission":
                skipped_sha = hashlib.sha256(self.data).hexdigest()
                if skipped_sha == before_sha:
                    raise TapeIntegrityError("restore omission left tape unchanged")
                raise TapeRestoreError("simulated restore omission detected")
            # RESTORE
            self.data[start:start + span] = backup
            # VERIFY
            after_bytes = bytes(self.data)
            after_sha = hashlib.sha256(after_bytes).hexdigest()
            if after_bytes != before_bytes or after_sha != before_sha:
                self.all_restores_verified = False
                raise TapeRestoreError("restore byte or SHA-256 verification failed")
            restored_ok = True
            self.completed_loans += 1
            receipt = {
                "loan_id": loan_id,
                "before_sha256": before_sha,
                "disturbed_sha256": disturbed_sha,
                "after_sha256": after_sha,
                "restored": True,
                "sha256_restored": after_sha == before_sha,
                "bytes_restored": after_bytes == before_bytes,
                "spec_sha256": hashlib.sha256(payload).hexdigest(),
                "result_sha256": hashlib.sha256(result_json.encode("ascii")).hexdigest(),
                "slot_start": start,
                "slot_span": span,
            }
            self.receipts.append(receipt)
            return result, receipt
        finally:
            if not restored_ok:
                self.data[start:start + span] = backup
                clean_sha = hashlib.sha256(self.data).hexdigest()
                if clean_sha != before_sha or bytes(self.data) != before_bytes:
                    self.all_restores_verified = False
            self.active_loans.discard(loan_id)


def tape_eval(tape, spec, eval_fn):
    result, receipt = tape.run_cycle(spec, eval_fn)
    if not receipt["restored"] or not receipt["sha256_restored"] or not receipt["bytes_restored"]:
        raise TapeRestoreError("tape receipt failed restoration flags")
    if receipt["disturbed_sha256"] == receipt["before_sha256"]:
        raise TapeIntegrityError("disturbed digest equals original digest")
    enriched = dict(result)
    enriched["catalytic_tape"] = receipt
    return enriched, receipt


def pair_commitment(digest_a, digest_b):
    text = "W37F_PAIRED_ARMS|" + digest_a + "|" + digest_b
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def verify_pair_commitment(digest_a, digest_b, commitment):
    if not digest_a or not digest_b:
        return False
    return pair_commitment(digest_a, digest_b) == commitment


def make_donor_rotation():
    d = DIM
    rng = random.Random(seed_from_label("W37F|DONOR_ARCH|ROT|V1"))
    rows = []
    for _ in range(d):
        accepted = False
        for _attempt in range(64):
            candidate = normal_vector(rng, d)
            for basis in rows:
                projection = dot_product(candidate, basis)
                candidate = [candidate[k] - projection * basis[k] for k in range(d)]
            nv = vector_norm(candidate)
            if nv > 1e-9:
                rows.append([value / nv for value in candidate])
                accepted = True
                break
        if not accepted:
            raise RuntimeError("orthogonal rotation construction failed")
    return rows


def donor_features(x, rotation):
    d = DIM
    rotated = []
    for i in range(d):
        rotated.append(dot_product(rotation[i], x))
    features = []
    for i in range(d):
        a = rotated[i]
        b = rotated[(i + 1) % d]
        value = 0.80 * a + 0.35 * math.tanh(1.2 * a) + 0.15 * math.tanh(a * b)
        features.append(value)
    return features


def fit_affine_decoder(donor_rows, target_rows, ridge_lambda):
    n = len(donor_rows)
    if n == 0 or n != len(target_rows):
        raise ValueError("decoder fit requires matching nonempty rows")
    means = []
    stds = []
    for j in range(DIM):
        mean_j = sum(row[j] for row in donor_rows) / float(n)
        variance = sum((row[j] - mean_j) * (row[j] - mean_j) for row in donor_rows) / float(n)
        std_j = math.sqrt(variance)
        means.append(mean_j)
        stds.append(std_j if std_j > 1e-12 else 1.0)
    p = DIM + 1
    normal_a = [[0.0] * p for _ in range(p)]
    normal_b = [[0.0] * DIM for _ in range(p)]
    for drow, target in zip(donor_rows, target_rows):
        z = [(drow[j] - means[j]) / stds[j] for j in range(DIM)]
        z.append(1.0)
        for j in range(p):
            zj = z[j]
            for k in range(j, p):
                normal_a[j][k] += zj * z[k]
            for out_index in range(DIM):
                normal_b[j][out_index] += zj * target[out_index]
    for j in range(p):
        for k in range(j + 1, p):
            normal_a[k][j] = normal_a[j][k]
    for j in range(DIM):
        normal_a[j][j] += ridge_lambda
    weights = solve_linear_system_multi(normal_a, normal_b)
    return {
        "weights": weights,
        "donor_means": means,
        "donor_stds": stds,
        "parameter_count": p * DIM,
        "ridge_lambda": ridge_lambda,
    }


def apply_affine_decoder(decoder, donor_rows):
    means = decoder["donor_means"]
    stds = decoder["donor_stds"]
    weights = decoder["weights"]
    p = DIM + 1
    output_rows = []
    for drow in donor_rows:
        z = [(drow[j] - means[j]) / stds[j] for j in range(DIM)]
        z.append(1.0)
        reconstructed = []
        for out_index in range(DIM):
            value = 0.0
            for j in range(p):
                value += z[j] * weights[j][out_index]
            reconstructed.append(value)
        output_rows.append(reconstructed)
    return output_rows


def run_blind_benchmark(tape, check):
    dataset_cache = {}
    for task in TASKS:
        for dataset_seed in TRAIN_SEEDS:
            data = generate_task_data(task, dataset_seed, TRAIN_SAMPLES, TEST_SAMPLES)
            check(data["train_digest"] != data["test_digest"], "train and fresh held-out digests must differ")
            check(data["oracle_returned"] is False, "generator must not return oracle direction")
            models = {}
            for arm in ARMS:
                model = fit_readout(arm, data["train_x"], data["train_y"], RIDGE_LAMBDA)
                check(model["parameter_count"] == PARAM_COUNT, "arm parameter count must equal budget")
                check(len(model["weights"]) == DIM, "arm slope length must equal feature dimension")
                check(model["train_digest"] == data["train_digest"], "both arms must fit identical training digest")
                models[arm] = model
            check(models["j_space"]["parameter_count"] == models["linear"]["parameter_count"], "parameter parity")
            check(models["j_space"]["train_digest"] == models["linear"]["train_digest"], "training-example parity")
            sample_x = data["train_x"][0]
            check(len(feature_map(sample_x, "j_space")) == len(feature_map(sample_x, "linear")), "feature length parity")
            check(len(feature_map(sample_x, "linear")) == DIM, "feature dimension parity")
            dataset_cache[(task, dataset_seed)] = {"data": data, "models": models}

    blind = {}
    for task in TASKS:
        blind[task] = {}
        for regime in REGIMES:
            regime_result = {}
            for arm in ARMS:
                per_seed = []
                for dataset_seed in TRAIN_SEEDS:
                    entry = dataset_cache[(task, dataset_seed)]
                    data = entry["data"]
                    model = entry["models"][arm]
                    sigma = regime["j_space_sigma"] if arm == "j_space" else regime["linear_sigma"]
                    spec = {
                        "kind": "blind_matched_eval",
                        "task": task,
                        "dataset_seed": dataset_seed,
                        "arm": arm,
                        "regime": regime["name"],
                        "sigma": sigma,
                        "noise_draws": NOISE_DRAWS,
                    }

                    def eval_fn(decoded, _model=model, _data=data, _sigma=sigma, _task=task, _ds=dataset_seed):
                        accuracy = evaluate_model_with_noise(
                            _model,
                            _data["test_x"],
                            _data["test_y"],
                            _sigma,
                            NOISE_DRAWS,
                            _task,
                            _ds,
                        )
                        return {
                            "task": _task,
                            "dataset_seed": _ds,
                            "arm": _model["arm"],
                            "regime": decoded["regime"],
                            "sigma": _sigma,
                            "train_digest": _model["train_digest"],
                            "test_digest": _data["test_digest"],
                            "accuracy": accuracy,
                        }

                    result, receipt = tape_eval(tape, spec, eval_fn)
                    check(receipt["sha256_restored"], "blind evaluation must restore tape SHA-256")
                    check(result["arm"] == arm and result["sigma"] == sigma, "blind evaluation identity mismatch")
                    per_seed.append(result)
                regime_result[arm] = aggregate_seed_results(per_seed)
            j_mean = regime_result["j_space"]["accuracy_mean"]
            linear_mean = regime_result["linear"]["accuracy_mean"]
            regime_result["gap_j_minus_linear"] = round6(j_mean - linear_mean)
            regime_result["winner"] = winner_name(j_mean, linear_mean, tie_tol=0.005)
            regime_result["scales"] = {
                "j_space_sigma": regime["j_space_sigma"],
                "linear_sigma": regime["linear_sigma"],
            }
            regime_result["matched_noise_arms_equal"] = abs(regime["j_space_sigma"] - regime["linear_sigma"]) < 1e-12
            blind[task][regime["name"]] = regime_result
    return blind, dataset_cache


def run_donor_benchmark(tape, dataset_cache, check):
    rotation = make_donor_rotation()
    output = {}
    for task in TASKS:
        entry = dataset_cache[(task, DONOR_DATASET_SEED)]
        data = entry["data"]
        models = entry["models"]
        anchor_rng = random.Random(seed_from_label("W37F|donor_anchors|%s|%d" % (task, DONOR_DATASET_SEED)))
        anchors_x = [normal_vector(anchor_rng, DIM) for _ in range(DONOR_ANCHORS)]
        anchor_donor = [donor_features(x, rotation) for x in anchors_x]
        decoder_aligned = fit_affine_decoder(anchor_donor, anchors_x, DONOR_ALIGN_LAMBDA)
        permutation = list(range(DONOR_ANCHORS))
        scramble_rng = random.Random(seed_from_label("W37F|donor_scramble|%s|%d" % (task, DONOR_DATASET_SEED)))
        scramble_rng.shuffle(permutation)
        scrambled_rows = [anchor_donor[permutation[i]] for i in range(DONOR_ANCHORS)]
        decoder_scrambled = fit_affine_decoder(scrambled_rows, anchors_x, DONOR_ALIGN_LAMBDA)
        test_donor = [donor_features(x, rotation) for x in data["test_x"]]
        xhats = {
            "aligned": apply_affine_decoder(decoder_aligned, test_donor),
            "unaligned": [row[:] for row in test_donor],
            "scrambled": apply_affine_decoder(decoder_scrambled, test_donor),
        }
        anchor_digest = rows_digest(anchors_x)
        check(anchor_digest != data["train_digest"], "public anchors must be distinct from training objects")
        check(anchor_digest != data["test_digest"], "public anchors must be distinct from held-out objects")
        task_result = {
            "protocol": {
                "task": task,
                "dataset_seed": DONOR_DATASET_SEED,
                "anchor_count": DONOR_ANCHORS,
                "anchor_labels_used": False,
                "anchor_digest": anchor_digest,
                "alignment_ridge_lambda": DONOR_ALIGN_LAMBDA,
                "alignment_parameter_count": (DIM + 1) * DIM,
                "receiver_feature_map": "computed by frozen receiver arm after decoder output",
                "evaluation_objects": "fresh held-out primary test split, never used for receiver fit or anchor alignment",
            },
            "receiver_arms": {},
        }
        for arm in ARMS:
            model = models[arm]
            digest_before = model_digest(model)
            controls = {}
            for control in ("aligned", "unaligned", "scrambled"):
                controls[control] = {}
                for regime_name, sigma, draws in (("clean_0.0", 0.0, 1), ("matched_0.08", 0.08, NOISE_DRAWS)):
                    spec = {
                        "kind": "donor_transfer_eval",
                        "task": task,
                        "receiver_arm": arm,
                        "alignment_control": control,
                        "regime": regime_name,
                        "sigma": sigma,
                        "noise_draws": draws,
                    }

                    def eval_fn(decoded, _model=model, _xhat=xhats[control], _labels=data["test_y"], _sigma=sigma, _draws=draws, _task=task, _ds=DONOR_DATASET_SEED):
                        accuracy = evaluate_model_with_noise(
                            _model,
                            _xhat,
                            _labels,
                            _sigma,
                            _draws,
                            _task,
                            _ds,
                        )
                        return {
                            "task": _task,
                            "receiver_arm": _model["arm"],
                            "alignment_control": decoded["alignment_control"],
                            "regime": decoded["regime"],
                            "sigma": _sigma,
                            "accuracy": accuracy,
                        }

                    result, receipt = tape_eval(tape, spec, eval_fn)
                    check(receipt["sha256_restored"], "donor evaluation must restore tape SHA-256")
                    controls[control][regime_name] = result
            digest_after = model_digest(model)
            check(digest_before == digest_after, "frozen receiver must not change during donor alignment")
            task_result["receiver_arms"][arm] = {
                "frozen_receiver_digest_before": digest_before,
                "frozen_receiver_digest_after": digest_after,
                "frozen_receiver_unchanged": digest_before == digest_after,
                "controls": controls,
            }
        output[task] = task_result
    return output


def run_negative_controls(tape, paired_digests, check):
    results = {}

    before_bytes = bytes(tape.data)
    before_sha = tape.sha256()
    dirty_killed = False
    dirty_error = ""
    try:
        tape.run_cycle(
            {"kind": "negative_control", "name": "dirty_first_step"},
            lambda decoded: {"ok": True},
            fault="dirty_first_step",
        )
    except TapeIntegrityError as exc:
        dirty_killed = True
        dirty_error = str(exc)
    after_bytes = bytes(tape.data)
    after_sha = tape.sha256()
    check(dirty_killed, "dirty-first-step corruption must be killed")
    check(after_sha == before_sha and after_bytes == before_bytes, "dirty-first-step kill must restore tape")
    results["dirty_first_step_kill"] = {
        "killed": dirty_killed,
        "exception": dirty_error,
        "before_sha256": before_sha,
        "after_sha256": after_sha,
        "restored": after_sha == before_sha and after_bytes == before_bytes,
    }

    before_bytes = bytes(tape.data)
    before_sha = tape.sha256()
    omission_killed = False
    omission_error = ""
    try:
        tape.run_cycle(
            {"kind": "negative_control", "name": "paired_omission_tape"},
            lambda decoded: {"ok": True},
            fault="paired_omission",
        )
    except TapeIntegrityError as exc:
        omission_killed = True
        omission_error = str(exc)
    after_bytes = bytes(tape.data)
    after_sha = tape.sha256()
    check(omission_killed, "paired-omission extraction corruption must be killed")
    check(after_sha == before_sha and after_bytes == before_bytes, "paired-omission kill must restore tape")
    results["paired_omission_tape_kill"] = {
        "killed": omission_killed,
        "exception": omission_error,
        "before_sha256": before_sha,
        "after_sha256": after_sha,
        "restored": after_sha == before_sha and after_bytes == before_bytes,
    }

    digest_a, digest_b = paired_digests
    commitment = pair_commitment(digest_a, digest_b)
    both_present_ok = verify_pair_commitment(digest_a, digest_b, commitment)
    omitted_ok = verify_pair_commitment(digest_a, "", commitment)
    check(both_present_ok, "paired commitment must verify with both arm digests")
    check(not omitted_ok, "paired commitment must reject omitted second arm")
    results["paired_omission_commitment_kill"] = {
        "digest_a": digest_a,
        "digest_b": digest_b,
        "commitment_sha256": commitment,
        "both_present_verifies": both_present_ok,
        "omitted_second_verifies": omitted_ok,
        "omitted_second_killed": not omitted_ok,
    }

    before_bytes = bytes(tape.data)
    before_sha = tape.sha256()
    restore_killed = False
    restore_error = ""
    try:
        tape.run_cycle(
            {"kind": "negative_control", "name": "restore_omission"},
            lambda decoded: {"ok": True},
            fault="restore_omission",
        )
    except TapeRestoreError as exc:
        restore_killed = True
        restore_error = str(exc)
    after_bytes = bytes(tape.data)
    after_sha = tape.sha256()
    check(restore_killed, "restore omission must be killed")
    check(after_sha == before_sha and after_bytes == before_bytes, "restore omission cleanup must restore tape")
    results["restore_omission_kill"] = {
        "killed": restore_killed,
        "exception": restore_error,
        "before_sha256": before_sha,
        "after_sha256": after_sha,
        "restored": after_sha == before_sha and after_bytes == before_bytes,
    }
    return results


def build_honest_findings(blind_results):
    findings = []
    matched_names = [item["name"] for item in REGIMES if item["name"].startswith("matched_")]
    linear_task = blind_results["linear_sign"]
    curved_task = blind_results["curved_bilinear"]
    linear_cells = []
    for name in matched_names:
        j_score = linear_task[name]["j_space"]["accuracy_mean"]
        linear_score = linear_task[name]["linear"]["accuracy_mean"]
        linear_cells.append((name, j_score, linear_score))
    if all(linear_score >= j_score - 0.005 for _, j_score, linear_score in linear_cells):
        detail = "; ".join("%s J=%.4f linear=%.4f" % (name, j_score, linear_score) for name, j_score, linear_score in linear_cells)
        findings.append("On the linear-sign task under every matched-noise regime, linear ridge ties or beats J-space: " + detail + ".")
    else:
        detail = "; ".join("%s J=%.4f linear=%.4f" % (name, j_score, linear_score) for name, j_score, linear_score in linear_cells)
        findings.append("Linear ridge does not tie or beat J-space in every matched linear-sign regime; exact cells: " + detail + ".")

    curved_wins = []
    curved_cells = []
    for name in matched_names:
        j_score = curved_task[name]["j_space"]["accuracy_mean"]
        linear_score = curved_task[name]["linear"]["accuracy_mean"]
        curved_cells.append((name, j_score, linear_score))
        if j_score > linear_score + 0.005:
            curved_wins.append(name)
    curved_detail = "; ".join("%s J=%.4f linear=%.4f" % (name, j_score, linear_score) for name, j_score, linear_score in curved_cells)
    if len(curved_wins) == len(matched_names):
        findings.append("On the curved/bilinear task, J-space beats linear ridge in every matched-noise regime: " + curved_detail + ".")
    elif curved_wins:
        findings.append("On the curved/bilinear task, J-space beats linear ridge in matched regimes " + ", ".join(curved_wins) + "; all cells: " + curved_detail + ".")
    else:
        findings.append("On the curved/bilinear task, J-space does not beat linear ridge in any matched-noise regime; reported as a negative result: " + curved_detail + ".")

    for task in TASKS:
        swapped = blind_results[task]["swapped_0.45_0.08"]
        j_score = swapped["j_space"]["accuracy_mean"]
        linear_score = swapped["linear"]["accuracy_mean"]
        findings.append(
            "Swapped 0.45/0.08 control on %s: J-space %.4f vs linear %.4f (observed winner: %s); both arms remain coefficient-matched and fit-blind."
            % (task, j_score, linear_score, swapped["winner"])
        )
    return findings


def build_donor_findings(donor_results):
    lines = []
    cells = []
    for task in TASKS:
        for arm in ARMS:
            controls = donor_results[task]["receiver_arms"][arm]["controls"]
            aligned = controls["aligned"]["clean_0.0"]["accuracy"]["mean"]
            unaligned = controls["unaligned"]["clean_0.0"]["accuracy"]["mean"]
            scrambled = controls["scrambled"]["clean_0.0"]["accuracy"]["mean"]
            frozen = donor_results[task]["receiver_arms"][arm]["frozen_receiver_unchanged"]
            cells.append((task, arm, aligned, unaligned, scrambled, frozen))
            lines.append(
                "Donor clean transfer %s/%s receiver: aligned=%.4f unaligned=%.4f scrambled=%.4f frozen_receiver_unchanged=%s."
                % (task, arm, aligned, unaligned, scrambled, frozen)
            )
    if all(aligned > max(unaligned, scrambled) + 0.05 for _, _, aligned, unaligned, scrambled, _ in cells):
        lines.insert(0, "Public-anchor aligned donor exceeds both unaligned and scrambled controls by more than 0.05 in every clean receiver/task cell.")
    else:
        lines.insert(0, "Public-anchor aligned donor does not exceed both controls by more than 0.05 in every clean receiver/task cell; see exact figures.")
    return lines


def main():
    assertion_count = 0

    def check(condition, message):
        nonlocal assertion_count
        assertion_count += 1
        if not condition:
            raise AssertionError(message)

    tape = CatalyticTape(16384, "W37F_OP52_KBQA_CATALYTIC_TAPE_V1")

    reported = neo_reported_refutation()
    expected_reported = (
        ("asymmetric_0.08_0.45", 32, 24, "j_space"),
        ("matched_0.08_0.08", 32, 31, "j_space"),
        ("matched_0.45_0.45", 26, 24, "j_space"),
        ("swapped_0.45_0.08", 26, 31, "linear"),
        ("zero_0.0_0.0", 32, 32, "tie"),
    )
    check(len(reported["rows"]) == len(expected_reported), "reported refutation row count")
    for row, expected in zip(reported["rows"], expected_reported):
        check(row["regime"] == expected[0], "reported regime label")
        check(row["j_space_correct"] == expected[1], "reported J-space count")
        check(row["linear_correct"] == expected[2], "reported linear count")
        check(row["winner"] == expected[3], "reported winner")

    local_spec = {
        "kind": "known_w_local_refutation",
        "dimension": 32,
        "items": 32,
        "fixed_point_scale": 4096,
        "note": "pure-stdlib deterministic known-w diagnostic",
    }
    local_result, local_receipt = tape_eval(tape, local_spec, lambda decoded: local_known_w_refutation())
    check(local_receipt["sha256_restored"], "local known-w replay must restore tape SHA-256")
    local_rows = {row["regime"]: row for row in local_result["rows"]}
    check(local_rows["zero_0.0_0.0"]["j_space_correct"] == local_rows["zero_0.0_0.0"]["linear_correct"], "zero-noise identity must tie")
    for row in local_result["rows"]:
        check(0 <= row["j_space_correct"] <= 32, "local J-space count bounds")
        check(0 <= row["linear_correct"] <= 32, "local linear count bounds")

    blind_results, dataset_cache = run_blind_benchmark(tape, check)
    donor_results = run_donor_benchmark(tape, dataset_cache, check)
    pair_j = blind_results["linear_sign"]["matched_0.08_0.08"]["j_space"]["per_seed"][0]["catalytic_tape"]["result_sha256"]
    pair_linear = blind_results["linear_sign"]["matched_0.08_0.08"]["linear"]["per_seed"][0]["catalytic_tape"]["result_sha256"]
    negative_controls = run_negative_controls(tape, (pair_j, pair_linear), check)

    check(tape.sha256() == tape.initial_sha256, "final tape digest must equal seeded initial digest")
    check(len(tape.active_loans) == 0, "all tape loans must be returned")
    check(tape.all_restores_verified, "all tape restores must be verified")
    check(all(receipt["sha256_restored"] and receipt["bytes_restored"] for receipt in tape.receipts), "all normal loan receipts must verify restoration")

    findings = build_honest_findings(blind_results)
    donor_findings = build_donor_findings(donor_results)
    receipt_chain_text = "|".join(receipt["result_sha256"] for receipt in tape.receipts)
    receipt_chain_sha = hashlib.sha256(receipt_chain_text.encode("ascii")).hexdigest()

    payload = {
        "module": "compass_wave37f_op52_blind_j_fix",
        "wave": "37F",
        "purpose": "Pure-stdlib OP52 leak-free blind J-space versus linear ridge fix with catalytic tape and third-donor controls.",
        "source_notices": {
            "op52_refutation": "NEO-20261215133750",
            "op163_router_context": "NEO-20261216005901 (boundary context only; this file implements the OP52 fix).",
            "supplied_artifact_paths": [
                "CAT_CAS/active/birth_of_a_compass/neon_compass_aids/knowability_bridge/unite_4pillars_grand_v15_1.py",
                "CAT_CAS/active/birth_of_a_compass/neon_compass_aids/knowability_bridge/unite_4pillars_grand_v15_1_results.json",
                "CAT_CAS/active/birth_of_a_compass/neon_compass_aids/knowability_bridge/v11_modular_core/plugin_codebook_head2head.c",
            ],
        },
        "known_w_refutation": {
            "neo_reported": reported,
            "stdlib_mechanism_replay": local_result,
            "replay_note": "The supplied NEO table is preserved verbatim. The stdlib replay independently demonstrates the fixed-row noise-assignment artifact with pure-stdlib RNG and fixed-point scoring; it is not a bit-identical NumPy PCG64 replay.",
        },
        "blind_benchmark": {
            "protocol": {
                "feature_dimension": DIM,
                "parameter_count_per_arm": PARAM_COUNT,
                "ridge_lambda": RIDGE_LAMBDA,
                "train_samples_per_seed": TRAIN_SAMPLES,
                "held_out_test_samples": TEST_SAMPLES,
                "train_seeds": list(TRAIN_SEEDS),
                "noise_draws_per_evaluation": NOISE_DRAWS,
                "linear_feature_map": "phi_i(x) = x_i",
                "j_space_feature_map": "phi_i(x) = x_i + 1.0 * x_i * x_{(i+1) mod D}; fixed nonlinear/bilinear residual-map",
                "fit_procedure": "Identical ridge normal equations on standardized features with unpenalized intercept; fitter receives only public training (x,y) examples.",
                "oracle_access_during_fit": False,
                "oracle_leak_guard": "True w or c is local to generate_task_data and never returned; only train/test x,y and digests enter the fitter.",
                "readout_perturbation": "After fit, slope vector is normalized to unit u and fitted scale s; evaluation uses bias + s*(u + sigma*z) dot standardized_features(x); identical common noise z draws are shared across arms and regimes for each task and dataset seed.",
                "coefficient_parity_asserted": True,
                "query_distribution_parity_asserted": True,
                "fresh_holdout_asserted": True,
                "regimes": [dict(regime) for regime in REGIMES],
                "tasks": {
                    "linear_sign": "label = +1 if w dot x >= 0 else -1; w is a normalized Gaussian direction never returned to the fitter.",
                    "curved_bilinear": "label = +1 if sum_i c_i*x_i*x_{(i+1) mod D} >= 0 else -1; c is a balanced +/-1 vector never returned to the fitter.",
                },
            },
            "results": blind_results,
            "honest_findings": findings,
        },
        "third_donor_architecture": {
            "protocol": {
                "description": "Frozen primary receivers are evaluated on held-out objects whose receiver inputs come from a third nonlinearly warped, orthogonally mixed donor map. A ridge affine decoder donor->x is fit using unlabeled public anchors only; receiver weights, feature map, standardizer, and readout remain frozen.",
                "donor_map": "u = Q x with orthogonal Q; d_i = 0.80*u_i + 0.35*tanh(1.2*u_i) + 0.15*tanh(u_i*u_{(i+1) mod D})",
                "alignment": "Ridge affine decoder fit from donor anchor embeddings to public anchor x coordinates; scrambled control shuffles donor-anchor pairings; unaligned control feeds donor embedding directly as x.",
                "anchor_count": DONOR_ANCHORS,
                "anchor_labels_used": False,
                "alignment_ridge_lambda": DONOR_ALIGN_LAMBDA,
                "dataset_seed": DONOR_DATASET_SEED,
                "donor_regimes": ["clean_0.0", "matched_0.08"],
            },
            "results": donor_results,
            "honest_findings": donor_findings,
        },
        "catalytic_tape": {
            "carrier": "catalytic_tape",
            "loop": "borrow -> disturb -> extract -> restore -> verify",
            "size_bytes": tape.size,
            "seed_label": tape.seed_label,
            "seed_sha256": tape.initial_sha256,
            "final_sha256": tape.sha256(),
            "normal_loans_completed": tape.completed_loans,
            "fault_attempts_triggered": tape.fault_attempts,
            "normal_loan_receipt_count": len(tape.receipts),
            "receipt_chain_sha256": receipt_chain_sha,
            "all_restores_verified": tape.all_restores_verified,
            "all_receipts_restored": all(receipt["sha256_restored"] and receipt["bytes_restored"] for receipt in tape.receipts),
            "active_loans_empty": len(tape.active_loans) == 0,
            "negative_controls": negative_controls,
        },
        "assertions": {
            "count": assertion_count,
            "all_passed": True,
        },
    }

    out_name = os.path.splitext(os.path.basename(__file__))[0] + "_results.json"
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), out_name)
    with open(out_path, "w", encoding="ascii", newline="\n") as handle:
        json.dump(payload, handle, sort_keys=True, indent=2, ensure_ascii=True)
        handle.write("\n")

    blind_summary = {}
    for task in TASKS:
        blind_summary[task] = {}
        for regime in REGIMES:
            name = regime["name"]
            cell = blind_results[task][name]
            blind_summary[task][name] = {
                "j_space": cell["j_space"]["accuracy_mean"],
                "linear": cell["linear"]["accuracy_mean"],
                "winner": cell["winner"],
            }

    donor_summary = {}
    for task in TASKS:
        donor_summary[task] = {}
        for arm in ARMS:
            controls = donor_results[task]["receiver_arms"][arm]["controls"]
            donor_summary[task][arm] = {
                "aligned_clean": controls["aligned"]["clean_0.0"]["accuracy"]["mean"],
                "unaligned_clean": controls["unaligned"]["clean_0.0"]["accuracy"]["mean"],
                "scrambled_clean": controls["scrambled"]["clean_0.0"]["accuracy"]["mean"],
                "frozen_receiver_unchanged": donor_results[task]["receiver_arms"][arm]["frozen_receiver_unchanged"],
            }

    summary = {
        "module": "compass_wave37f_op52_blind_j_fix",
        "status": "PASS",
        "results_file": out_name,
        "known_w_neo_reported": {
            row["regime"]: [row["j_space_correct"], row["linear_correct"], row["winner"]]
            for row in reported["rows"]
        },
        "known_w_stdlib_replay": {
            row["regime"]: [row["j_space_correct"], row["linear_correct"], row["winner"]]
            for row in local_result["rows"]
        },
        "blind_accuracy": blind_summary,
        "donor_clean_accuracy": donor_summary,
        "honest_findings": findings,
        "donor_findings": donor_findings,
        "tape": {
            "seed_sha256": tape.initial_sha256,
            "final_sha256": tape.sha256(),
            "normal_loans_completed": tape.completed_loans,
            "receipt_chain_sha256": receipt_chain_sha,
            "all_restores_verified": tape.all_restores_verified,
            "negative_kills": {
                "dirty_first_step": negative_controls["dirty_first_step_kill"]["killed"],
                "paired_omission_tape": negative_controls["paired_omission_tape_kill"]["killed"],
                "paired_omission_commitment": negative_controls["paired_omission_commitment_kill"]["omitted_second_killed"],
                "restore_omission": negative_controls["restore_omission_kill"]["killed"],
            },
        },
        "assertions_passed": assertion_count,
    }
    print(json.dumps(summary, sort_keys=True, separators=(",", ":"), ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
