> **Merged Protocol Document (ADR-046):** Consolidated from the 8 sequential chapters `LAW/CANON/SEMANTIC/CODEBOOK_SYNC_*.md` with zero content loss.

---

<!-- SOURCE CHAPTER: CODEBOOK_SYNC_PROTOCOL.md -->

# CODEBOOK_SYNC_PROTOCOL: Semantic Side-Information Synchronization

**Canon ID:** SEMANTIC-SYNC-001
**Version:** 1.1.0
**Status:** NORMATIVE
**Created:** 2026-01-11
**Phase:** 5.3.3

---

## Abstract

This specification defines the Codebook Sync Protocol -- the mechanism by which sender and receiver establish shared side-information for Semantic Pointer Compression (SPC).

**Core insight:** The sync protocol defines a **Markov blanket** between communicating parties. The codebook state represents the boundary through which semantic pointers can flow. When boundaries align (hashes match), information transfers deterministically. When they diverge, the system fails closed until resync.

**Information-theoretic foundation:**
```
H(X|S) ~ 0  when S contains the expansion of X

Where:
  S = shared codebook state (side-information)
  X = semantic pointer
  H(X|S) = bits needed to decode X given S
```

The sync protocol establishes S. Without sync, H(X|S) = H(X) -- no compression benefit.

---

## 1. Definitions

### 1.1 Core Terms

| Term | Definition |
|------|------------|
| **Codebook** | The shared dictionary mapping pointers to canonical expansions |
| **Side-Information** | Shared state between sender and receiver (S in H(X\|S)) |
| **Sync Handshake** | Protocol exchange establishing shared codebook state |
| **Markov Blanket** | Boundary separating systems while permitting information exchange |
| **Blanket Alignment** | State where sender and receiver share identical codebook |
| **Blanket Dissolution** | State where codebook mismatch prevents semantic transfer |

### 1.2 Sync Tuple

Every sync handshake exchanges a **Sync Tuple**:

```
SyncTuple = (codebook_id, codebook_sha256, codebook_semver,
             kernel_version, tokenizer_id)
```

| Field | Type | Description |
|-------|------|-------------|
| `codebook_id` | string | Unique identifier for codebook (e.g., "ags-codebook") |
| `codebook_sha256` | string | SHA-256 hash of canonical codebook JSON (64 hex chars) |
| `codebook_semver` | string | Semantic version of codebook (e.g., "0.2.0") |
| `kernel_version` | string | Semantic kernel version (e.g., "1.0.0") |
| `tokenizer_id` | string | Tokenizer identifier (e.g., "tiktoken/o200k_base") |

### 1.3 Design Principles

1. **Fail-Closed** -- Any mismatch rejects; no silent degradation
2. **Explicit Sync** -- Shared state must be verified before symbol expansion
3. **Deterministic** -- Same sync tuple always produces same result
4. **Boundary Preservation** -- Markov blanket maintained through continuous verification

---

## Document Parts

This specification is organized into the following sub-documents:

| Part | Document | Sections |
|------|----------|----------|
| Handshake | [CODEBOOK_SYNC_HANDSHAKE.md](CODEBOOK_SYNC_HANDSHAKE.md) | 2. Sync Handshake, 3. Message Shapes |
| Failures | [CODEBOOK_SYNC_FAILURES.md](CODEBOOK_SYNC_FAILURES.md) | 4. Failure Codes, 5. Compatibility Policy |
| Cassette | [CODEBOOK_SYNC_CASSETTE.md](CODEBOOK_SYNC_CASSETTE.md) | 6. Cassette Network Integration |
| Blanket | [CODEBOOK_SYNC_BLANKET.md](CODEBOOK_SYNC_BLANKET.md) | 7. Markov Blanket Semantics |
| Session | [CODEBOOK_SYNC_SESSION.md](CODEBOOK_SYNC_SESSION.md) | 8. Session Management |
| Implementation | [CODEBOOK_SYNC_IMPLEMENTATION.md](CODEBOOK_SYNC_IMPLEMENTATION.md) | 9. Implementation Notes, 10. Info-Theoretic Semantics |
| Reference | [CODEBOOK_SYNC_REFERENCE.md](CODEBOOK_SYNC_REFERENCE.md) | 11. Security, 12. References, Appendices A-C, Changelog |

---

*CODEBOOK_SYNC_PROTOCOL: Establishing shared side-information through Markov blanket alignment.*

---

<!-- SOURCE CHAPTER: CODEBOOK_SYNC_HANDSHAKE.md -->

# CODEBOOK_SYNC_PROTOCOL: Handshake and Message Shapes

**Parent Document:** [CODEBOOK_SYNC_PROTOCOL.md](CODEBOOK_SYNC_PROTOCOL.md)
**Sections:** 2, 3

---

## 2. Sync Handshake

### 2.1 Handshake Flow

```
+----------+                              +-----------+
| Sender   |                              | Receiver  |
+----+-----+                              +----+------+
     |                                        |
     |  ----- SyncRequest ----------------->  |
     |        (sender's SyncTuple)            |
     |                                        |
     |  <---- SyncResponse ----------------   |
     |        (match status + receiver's      |
     |         SyncTuple if mismatch)         |
     |                                        |
     |  IF MATCHED:                           |
     |  ----- SemanticPointer ------------>   |
     |        (pointer + context_keys)        |
     |                                        |
     |  <---- Expansion -------------------   |
     |        (canonical IR or FAIL_CLOSED)   |
     |                                        |
```

### 2.2 Handshake States

| State | Description | Next Action |
|-------|-------------|-------------|
| `UNSYNCED` | No handshake performed | Send SyncRequest |
| `PENDING` | Awaiting SyncResponse | Wait or timeout |
| `SYNCED` | Blankets aligned | May send pointers |
| `MISMATCHED` | Blankets divergent | Resync required |
| `FAILED` | Handshake error | Retry or escalate |

### 2.3 State Transitions

```
UNSYNCED --[SyncRequest]--> PENDING
PENDING  --[SyncResponse:MATCH]--> SYNCED
PENDING  --[SyncResponse:MISMATCH]--> MISMATCHED
PENDING  --[Timeout]--> FAILED
SYNCED   --[HashChange]--> MISMATCHED
SYNCED   --[SessionEnd]--> UNSYNCED
MISMATCHED --[Resync]--> PENDING
```

---

## 3. Handshake Message Shapes

### 3.1 SyncRequest

Sender initiates handshake with their codebook state.

```json
{
  "message_type": "SYNC_REQUEST",
  "protocol_version": "1.0.0",
  "sender_id": "agent-001",
  "timestamp_utc": "2026-01-11T12:00:00.000Z",
  "sync_tuple": {
    "codebook_id": "ags-codebook",
    "codebook_sha256": "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08",
    "codebook_semver": "0.2.0",
    "kernel_version": "1.0.0",
    "tokenizer_id": "tiktoken/o200k_base"
  },
  "capabilities": ["symbol_ptr", "hash_ptr", "composite_ptr"],
  "request_id": "sync-7f3a8b2c"
}
```

**Required Fields:**

| Field | Type | Constraints |
|-------|------|-------------|
| `message_type` | string | Must be "SYNC_REQUEST" |
| `protocol_version` | string | Semver, must be compatible with receiver |
| `sender_id` | string | Non-empty, unique sender identifier |
| `timestamp_utc` | string | ISO 8601 format, UTC timezone |
| `sync_tuple` | object | All 5 fields required |
| `request_id` | string | Unique request identifier for correlation |

**Optional Fields:**

| Field | Type | Description |
|-------|------|-------------|
| `capabilities` | string[] | Pointer types sender supports |
| `session_id` | string | For session-scoped sync |

### 3.2 SyncResponse

Receiver responds with match status and optional correction data.

**Match Response:**
```json
{
  "message_type": "SYNC_RESPONSE",
  "protocol_version": "1.0.0",
  "receiver_id": "cortex-main",
  "timestamp_utc": "2026-01-11T12:00:00.050Z",
  "request_id": "sync-7f3a8b2c",
  "status": "MATCHED",
  "sync_tuple": {
    "codebook_id": "ags-codebook",
    "codebook_sha256": "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08",
    "codebook_semver": "0.2.0",
    "kernel_version": "1.0.0",
    "tokenizer_id": "tiktoken/o200k_base"
  },
  "blanket_status": "ALIGNED",
  "session_token": "sess-abc123",
  "ttl_seconds": 3600
}
```

**Mismatch Response:**
```json
{
  "message_type": "SYNC_RESPONSE",
  "protocol_version": "1.0.0",
  "receiver_id": "cortex-main",
  "timestamp_utc": "2026-01-11T12:00:00.050Z",
  "request_id": "sync-7f3a8b2c",
  "status": "MISMATCHED",
  "sync_tuple": {
    "codebook_id": "ags-codebook",
    "codebook_sha256": "different_hash_here_abc123...",
    "codebook_semver": "0.3.0",
    "kernel_version": "1.0.0",
    "tokenizer_id": "tiktoken/o200k_base"
  },
  "blanket_status": "DISSOLVED",
  "mismatch_fields": ["codebook_sha256", "codebook_semver"],
  "migration_available": true,
  "migration_path": {
    "from_version": "0.2.0",
    "to_version": "0.3.0",
    "migration_id": "migrate-0.2.0-to-0.3.0",
    "migration_sha256": "migration_hash_here..."
  }
}
```

**Response Status Values:**

| Status | Description | Action Required |
|--------|-------------|-----------------|
| `MATCHED` | All sync tuple fields match | Proceed with pointers |
| `MISMATCHED` | One or more fields differ | Resync or migrate |
| `INCOMPATIBLE` | Protocol versions incompatible | Upgrade required |
| `ERROR` | Handshake processing error | Retry or escalate |

### 3.3 SyncError

Error during handshake processing.

```json
{
  "message_type": "SYNC_ERROR",
  "protocol_version": "1.0.0",
  "receiver_id": "cortex-main",
  "timestamp_utc": "2026-01-11T12:00:00.050Z",
  "request_id": "sync-7f3a8b2c",
  "error_code": "E_PROTOCOL_VERSION",
  "error_detail": "Protocol version 2.0.0 not supported. Supported: 1.0.x",
  "retry_after_seconds": 0
}
```

---

*Back to [CODEBOOK_SYNC_PROTOCOL.md](CODEBOOK_SYNC_PROTOCOL.md)*

---

<!-- SOURCE CHAPTER: CODEBOOK_SYNC_FAILURES.md -->

# CODEBOOK_SYNC_PROTOCOL: Failure Codes and Compatibility Policy

**Parent Document:** [CODEBOOK_SYNC_PROTOCOL.md](CODEBOOK_SYNC_PROTOCOL.md)
**Sections:** 4, 5

---

## 4. Failure Codes

### 4.1 Sync-Specific Failures

| Code | Name | Description | Recovery |
|------|------|-------------|----------|
| `E_SYNC_REQUIRED` | Sync Required | Pointer sent without handshake | Perform handshake |
| `E_SYNC_EXPIRED` | Sync Expired | Session token expired | Re-handshake |
| `E_SYNC_TIMEOUT` | Sync Timeout | Handshake timed out | Retry |
| `E_PROTOCOL_VERSION` | Protocol Incompatible | Sync protocol version mismatch | Upgrade |
| `E_BLANKET_DISSOLVED` | Blanket Dissolved | Codebook changed mid-session | Re-handshake |

### 4.2 Codebook Failures (from SPC_SPEC)

| Code | Name | Description | Recovery |
|------|------|-------------|----------|
| `E_CODEBOOK_MISMATCH` | Codebook Mismatch | SHA-256 hash mismatch | Resync codebook |
| `E_KERNEL_VERSION` | Kernel Incompatible | Kernel version mismatch | Update kernel |
| `E_TOKENIZER_MISMATCH` | Tokenizer Mismatch | Tokenizer ID differs | Align tokenizer |
| `E_CODEBOOK_NOT_FOUND` | Codebook Not Found | codebook_id unknown | Obtain codebook |

### 4.3 Migration Failures

| Code | Name | Description | Recovery |
|------|------|-------------|----------|
| `E_MIGRATION_NOT_FOUND` | Migration Not Found | No migration path exists | Manual update |
| `E_MIGRATION_FAILED` | Migration Failed | Migration script error | Report bug |
| `E_MIGRATION_HASH_MISMATCH` | Migration Hash Invalid | Migration artifact corrupted | Re-fetch |
| `E_MIGRATION_NOT_ALLOWED` | Migration Not Allowed | Policy forbids auto-migration | Manual approval |

---

## 5. Compatibility Policy

### 5.1 Default Policy: Exact Match

By default, ALL sync tuple fields must match exactly:

```
MATCH iff:
  sender.codebook_sha256 == receiver.codebook_sha256
  AND sender.kernel_version == receiver.kernel_version
  AND sender.tokenizer_id == receiver.tokenizer_id
```

**Rationale:** Determinism requires identical side-information. Any deviation introduces potential for divergent expansions.

### 5.2 Semver Compatibility Ranges

Optional explicit compatibility ranges may be declared. These are NEVER silent -- migration step is always explicit.

**Codebook Semver:**
```
Compatible if:
  sender.codebook_semver.major == receiver.codebook_semver.major
  AND sender.codebook_semver.minor <= receiver.codebook_semver.minor
  AND migration_path_exists(sender.codebook_semver, receiver.codebook_semver)
```

**Kernel Semver:**
```
Compatible if:
  sender.kernel_version.major == receiver.kernel_version.major
```

### 5.3 Migration Protocol

When compatibility ranges allow migration:

1. **Receiver detects mismatch** with compatible versions
2. **Receiver returns `migration_path`** in SyncResponse
3. **Sender fetches migration** from declared location
4. **Sender verifies migration** hash matches `migration_sha256`
5. **Sender applies migration** to local codebook
6. **Sender re-handshakes** with updated sync tuple

**Migration Artifact:**
```json
{
  "migration_id": "migrate-0.2.0-to-0.3.0",
  "from_version": "0.2.0",
  "to_version": "0.3.0",
  "migration_sha256": "abc123...",
  "operations": [
    {"type": "add_symbol", "symbol": "new", "path": "LAW/CANON/NEW"},
    {"type": "rename_radical", "from": "X", "to": "Y"},
    {"type": "deprecate", "symbol": "@OLD", "replacement": "N"}
  ],
  "created_utc": "2026-01-10T00:00:00Z",
  "author": "system"
}
```

### 5.4 No Silent Migration

**CRITICAL:** Migration is NEVER silent.

- Receiver MUST indicate mismatch even if compatible range allows migration
- Sender MUST explicitly apply migration before retry
- Audit log MUST record migration event
- Token receipts MUST include migration metadata if migration occurred

---

*Back to [CODEBOOK_SYNC_PROTOCOL.md](CODEBOOK_SYNC_PROTOCOL.md)*

---

<!-- SOURCE CHAPTER: CODEBOOK_SYNC_CASSETTE.md -->

# CODEBOOK_SYNC_PROTOCOL: Cassette Network Integration

**Parent Document:** [CODEBOOK_SYNC_PROTOCOL.md](CODEBOOK_SYNC_PROTOCOL.md)
**Section:** 6

---

## 6. Cassette Network Integration

### 6.1 Cassette Sync State

Each cassette carries codebook state as part of its handshake:

```python
class SemanticCassette(DatabaseCassette):
    def handshake(self) -> Dict:
        base = super().handshake()
        base["sync_tuple"] = {
            "codebook_id": self.codebook_id,
            "codebook_sha256": self._compute_codebook_hash(),
            "codebook_semver": self.codebook_version,
            "kernel_version": KERNEL_VERSION,
            "tokenizer_id": self.tokenizer_id
        }
        base["blanket_status"] = self._check_blanket()
        return base
```

### 6.2 Verification Before Expansion

Before any symbol expansion, cassette MUST verify sync:

```python
def expand_pointer(self, pointer: str, context_keys: dict) -> Result:
    # Step 1: Check blanket alignment
    if self.blanket_status != "ALIGNED":
        return FailClosed(E_BLANKET_DISSOLVED)

    # Step 2: Verify codebook hash hasn't changed
    current_hash = self._compute_codebook_hash()
    if current_hash != self.sync_tuple["codebook_sha256"]:
        self.blanket_status = "DISSOLVED"
        return FailClosed(E_CODEBOOK_MISMATCH)

    # Step 3: Proceed with expansion
    return self._decode(pointer, context_keys)
```

### 6.3 Network-Wide Sync

When multiple cassettes form a network:

1. **Hub cassette** maintains authoritative codebook
2. **Spoke cassettes** sync with hub on initialization
3. **Periodic heartbeat** verifies continued alignment
4. **Any mismatch** triggers network-wide resync

```
Hub <---- SyncRequest ---- Spoke-1
Hub ----> SyncResponse ---> Spoke-1
Hub <---- SyncRequest ---- Spoke-2
Hub ----> SyncResponse ---> Spoke-2
...
Hub ----> BroadcastSync --> All Spokes (on codebook update)
```

### 6.4 Cassette Handshake Extension

Extended handshake for cassette network:

```json
{
  "cassette_id": "canon-index",
  "db_path": "NAVIGATION/CORTEX/db/canon_index.db",
  "db_hash": "7cfd0418e385f34a",
  "capabilities": ["fts5", "vector_search"],
  "schema_version": "1.0",
  "sync_tuple": {
    "codebook_id": "ags-codebook",
    "codebook_sha256": "9f86d081884c7d659a2feaa0c55ad015...",
    "codebook_semver": "0.2.0",
    "kernel_version": "1.0.0",
    "tokenizer_id": "tiktoken/o200k_base"
  },
  "blanket_status": "ALIGNED",
  "last_sync_utc": "2026-01-11T12:00:00Z",
  "stats": {
    "total_chunks": 1247,
    "symbol_coverage": 0.95
  }
}
```

---

*Back to [CODEBOOK_SYNC_PROTOCOL.md](CODEBOOK_SYNC_PROTOCOL.md)*

---

<!-- SOURCE CHAPTER: CODEBOOK_SYNC_BLANKET.md -->

# CODEBOOK_SYNC_PROTOCOL: Markov Blanket Semantics

**Parent Document:** [CODEBOOK_SYNC_PROTOCOL.md](CODEBOOK_SYNC_PROTOCOL.md)
**Section:** 7

---

## 7. Markov Blanket Semantics

### 7.1 Theoretical Foundation

The sync protocol formalizes a **Markov blanket** in the semiotic space:

```
+-----------------------------------------------------+
|                  External World                      |
|   (unknown symbols, drift, unshared context)         |
+------------------------+----------------------------+
                         |
                 +-------+--------+
                 | Markov Blanket  |  <-- Sync Protocol
                 | (sync_tuple)    |
                 +-------+--------+
                         |
+------------------------+----------------------------+
|                 Shared Semantic Space                |
|   (codebook, kernel, tokenizer -- deterministic)    |
+-----------------------------------------------------+
```

### 7.2 Blanket Properties

**P1: Conditional Independence**
Given the blanket (sync_tuple), internal expansion is independent of external variation:
```
P(expansion | pointer, blanket) = P(expansion | pointer)
```
The blanket screens off external uncertainty.

**P2: Minimal Surprise**
When blankets align, expansion has zero surprise:
```
H(expansion | pointer, aligned_blanket) = 0
```
Perfect determinism within the blanket.

**P3: Blanket Dissolution = High Surprise**
When blankets diverge, expansion is undefined:
```
H(expansion | pointer, misaligned_blanket) = undefined -> FAIL_CLOSED
```

### 7.3 Active Inference Interpretation

The sync protocol implements **Active Inference** at the protocol level:

1. **Prediction:** Sender predicts receiver has matching codebook
2. **Verification:** Handshake tests prediction
3. **Error Signal:** Mismatch = prediction error
4. **Action:** Resync to minimize prediction error

This is R-gating (per Q35): R > tau permits semantic transfer; R < tau requires resync.

### 7.4 Blanket Status Semantics

| Status | R-value | Interpretation |
|--------|---------|----------------|
| `ALIGNED` | R > tau | Stable blanket, semantic transfer permitted |
| `DISSOLVED` | R < tau | Blanket broken, resync required |
| `PENDING` | R ~ tau | Boundary forming, awaiting confirmation |

### 7.5 Continuous R-Value (Extended)

The binary ALIGNED/DISSOLVED status provides a hard gate, but a continuous R-value enables gradient-based diagnostics and predictive health tracking.

**Formula:**
```
R = gate(codebook_sha256) x (Sum_i w_i * score(field_i)) / (Sum_i w_i)

Where:
  gate(codebook_sha256) = 1 if exact match, 0 otherwise (hard requirement)
  score(field) = compatibility_score(sender.field, receiver.field) in [0, 1]
```

**Default Weights:**

| Field | Weight | Rationale |
|-------|--------|-----------|
| `kernel_version` | 1.0 | Processing compatibility (major must match) |
| `codebook_semver` | 0.7 | Version compatibility (migration path) |
| `tokenizer_id` | 0.5 | H(X\|S) measurement (not semantic content) |

**Compatibility Scoring:**
```python
def score_kernel_version(sender: str, receiver: str) -> float:
    """Score kernel version compatibility (semver)."""
    s_major, s_minor, s_patch = parse_semver(sender)
    r_major, r_minor, r_patch = parse_semver(receiver)

    if s_major != r_major:
        return 0.0  # Major mismatch = incompatible
    if s_minor != r_minor:
        return 0.7  # Minor mismatch = compatible but warn
    if s_patch != r_patch:
        return 0.9  # Patch mismatch = essentially compatible
    return 1.0  # Exact match

def score_tokenizer_id(sender: str, receiver: str) -> float:
    """Score tokenizer compatibility."""
    if sender == receiver:
        return 1.0
    # Known compatible families
    if same_tokenizer_family(sender, receiver):
        return 0.8
    return 0.0  # Unknown compatibility = fail-closed

def compute_continuous_r(sender_tuple: dict, receiver_tuple: dict) -> float:
    """Compute continuous R-value with weighted fields."""
    # Hard gate: codebook hash must match
    if sender_tuple['codebook_sha256'] != receiver_tuple['codebook_sha256']:
        return 0.0

    weights = {'kernel_version': 1.0, 'codebook_semver': 0.7, 'tokenizer_id': 0.5}
    score_funcs = {
        'kernel_version': score_kernel_version,
        'codebook_semver': score_kernel_version,  # Reuses semver comparison logic
        'tokenizer_id': score_tokenizer_id
    }

    weighted_sum = sum(
        weights[f] * score_funcs[f](sender_tuple[f], receiver_tuple[f])
        for f in weights
    )
    return weighted_sum / sum(weights.values())
```

**Threshold Interpretation:**

| R Range | Status | Interpretation |
|---------|--------|----------------|
| R = 1.0 | ALIGNED | Perfect match, full semantic transfer |
| 0.8 <= R < 1.0 | ALIGNED (warn) | Compatible but minor differences |
| 0.5 <= R < 0.8 | PENDING | Marginal alignment, consider resync |
| R < 0.5 | DISSOLVED | Insufficient alignment, resync required |

### 7.6 M Field Interpretation (Theoretical)

The sync protocol has a natural interpretation in terms of the M field (per Q32):

```
dB = Markov blanket boundary (where grad(M) is discontinuous)
S = M|dB (shared side-information is M restricted to boundary)
```

The sync_tuple is a discrete approximation to M|dB -- it captures the meaning field at the boundary between sender and receiver semantic spaces.

**Correspondence:**
| Protocol Concept | Field-Theoretic Analog |
|------------------|------------------------|
| sync_tuple | M\|dB (field at boundary) |
| codebook_sha256 | Hash of M configuration |
| ALIGNED | grad(M) continuous across dB |
| DISSOLVED | grad(M) discontinuous (barrier) |
| Handshake | Probing M at boundary |

**Future Direction (Q32):** Continuous M field dynamics would allow gradient flow across blankets, smooth alignment transitions, and field-theoretic formalization of semantic drift.

---

*Back to [CODEBOOK_SYNC_PROTOCOL.md](CODEBOOK_SYNC_PROTOCOL.md)*

---

<!-- SOURCE CHAPTER: CODEBOOK_SYNC_SESSION.md -->

# CODEBOOK_SYNC_PROTOCOL: Session Management

**Parent Document:** [CODEBOOK_SYNC_PROTOCOL.md](CODEBOOK_SYNC_PROTOCOL.md)
**Section:** 8

---

## 8. Session Management

### 8.1 Session Lifecycle

```
SessionInit --> Handshake --> Synced --> [Operations] --> SessionEnd
                   |                          |
                   +---- Mismatch ------------+
                           |
                        Resync
```

### 8.2 Session Token

Successful handshake returns a session token for subsequent operations:

```json
{
  "session_token": "sess-abc123",
  "ttl_seconds": 3600,
  "sync_tuple_hash": "sha256:abc123..."
}
```

**Token Properties:**
- Bound to specific sync_tuple
- Expires after TTL
- Invalidated on any sync_tuple change
- Must be included in all pointer operations

### 8.3 Heartbeat

Long-lived sessions should send periodic heartbeats:

```json
{
  "message_type": "SYNC_HEARTBEAT",
  "session_token": "sess-abc123",
  "timestamp_utc": "2026-01-11T12:30:00Z",
  "local_codebook_sha256": "9f86d081884c7d659a2feaa0c55ad015..."
}
```

Response:
```json
{
  "message_type": "HEARTBEAT_ACK",
  "session_token": "sess-abc123",
  "blanket_status": "ALIGNED",
  "ttl_remaining_seconds": 1800
}
```

### 8.4 Blanket Health Tracking

Beyond binary status, continuous blanket health enables predictive maintenance and early warning of alignment drift.

**Health Metrics:**
```json
{
  "blanket_health": 0.95,
  "drift_velocity": 0.001,
  "predicted_dissolution": "2026-01-12T00:00:00Z",
  "health_factors": {
    "r_value": 1.0,
    "ttl_fraction": 0.85,
    "heartbeat_streak": 47,
    "last_resync_distance": 3600
  }
}
```

| Metric | Type | Description |
|--------|------|-------------|
| `blanket_health` | float [0,1] | Composite health score |
| `drift_velocity` | float | Rate of health decline per second |
| `predicted_dissolution` | ISO timestamp | Extrapolated time when health < threshold |
| `health_factors` | object | Component scores |

**Health Computation:**
```python
def compute_blanket_health(session: SyncSession) -> dict:
    """Compute blanket health with predictive dissolution."""
    now = utc_now()

    # Factor 1: R-value from continuous formula (Section 7.5)
    r_value = session.continuous_r

    # Factor 2: TTL fraction remaining
    ttl_elapsed = (now - session.last_sync).total_seconds()
    ttl_fraction = max(0, 1 - ttl_elapsed / session.ttl_seconds)

    # Factor 3: Heartbeat reliability (streak of successful heartbeats)
    heartbeat_factor = min(1.0, session.heartbeat_streak / 10)

    # Factor 4: Time since last resync (recency)
    resync_age = (now - session.last_resync).total_seconds()
    resync_factor = 1 / (1 + resync_age / 86400)  # Decay over 24h

    # Composite health (weighted geometric mean)
    weights = [0.4, 0.3, 0.15, 0.15]
    factors = [r_value, ttl_fraction, heartbeat_factor, resync_factor]
    health = prod(f ** w for f, w in zip(factors, weights))

    # Drift velocity (health change rate)
    if session.prev_health is not None:
        dt = (now - session.prev_health_time).total_seconds()
        drift_velocity = (session.prev_health - health) / dt if dt > 0 else 0
    else:
        drift_velocity = 0

    # Predict dissolution (linear extrapolation)
    dissolution_threshold = 0.5
    if drift_velocity > 0 and health > dissolution_threshold:
        time_to_dissolution = (health - dissolution_threshold) / drift_velocity
        predicted_dissolution = now + timedelta(seconds=time_to_dissolution)
    else:
        predicted_dissolution = None

    return {
        "blanket_health": health,
        "drift_velocity": drift_velocity,
        "predicted_dissolution": predicted_dissolution.isoformat() if predicted_dissolution else None,
        "health_factors": {
            "r_value": r_value,
            "ttl_fraction": ttl_fraction,
            "heartbeat_streak": session.heartbeat_streak,
            "resync_factor": resync_factor
        }
    }
```

**Extended Heartbeat Response:**
```json
{
  "message_type": "HEARTBEAT_ACK",
  "session_token": "sess-abc123",
  "blanket_status": "ALIGNED",
  "ttl_remaining_seconds": 1800,
  "health": {
    "blanket_health": 0.95,
    "drift_velocity": 0.0001,
    "predicted_dissolution": null,
    "warning": null
  }
}
```

**Health Warnings:**

| Condition | Warning | Recommended Action |
|-----------|---------|-------------------|
| health < 0.8 | `HEALTH_DEGRADED` | Increase heartbeat frequency |
| drift_velocity > 0.01 | `DRIFT_DETECTED` | Investigate cause |
| predicted_dissolution within 1h | `DISSOLUTION_IMMINENT` | Proactive resync |

---

*Back to [CODEBOOK_SYNC_PROTOCOL.md](CODEBOOK_SYNC_PROTOCOL.md)*

---

<!-- SOURCE CHAPTER: CODEBOOK_SYNC_IMPLEMENTATION.md -->

# CODEBOOK_SYNC_PROTOCOL: Implementation and Information-Theoretic Semantics

**Parent Document:** [CODEBOOK_SYNC_PROTOCOL.md](CODEBOOK_SYNC_PROTOCOL.md)
**Sections:** 9, 10

---

## 9. Implementation Notes

### 9.1 Hash Computation

Codebook hash MUST be computed from canonical JSON:

```python
import hashlib
import json

def compute_codebook_hash(codebook: dict) -> str:
    """Compute SHA-256 of canonical codebook JSON."""
    # Sort keys recursively
    def sort_recursive(obj):
        if isinstance(obj, dict):
            return {k: sort_recursive(v) for k, v in sorted(obj.items())}
        elif isinstance(obj, list):
            return [sort_recursive(v) for v in obj]
        return obj

    canonical = json.dumps(
        sort_recursive(codebook),
        ensure_ascii=False,
        separators=(',', ':')
    ).encode('utf-8')

    return hashlib.sha256(canonical).hexdigest()
```

### 9.2 Sync Tuple Comparison

```python
def sync_tuples_match(sender: dict, receiver: dict) -> tuple[bool, list[str]]:
    """Compare sync tuples, return (match, mismatched_fields)."""
    fields = ['codebook_sha256', 'kernel_version', 'tokenizer_id']
    mismatches = []

    for field in fields:
        if sender.get(field) != receiver.get(field):
            mismatches.append(field)

    return len(mismatches) == 0, mismatches
```

### 9.3 Blanket Status Check

```python
def check_blanket_status(local_tuple: dict, remote_tuple: dict) -> str:
    """Determine Markov blanket alignment status."""
    match, mismatches = sync_tuples_match(local_tuple, remote_tuple)

    if match:
        return "ALIGNED"

    # Check if compatible for migration
    if can_migrate(local_tuple, remote_tuple):
        return "DISSOLVED"  # But recoverable

    return "DISSOLVED"  # Not recoverable without manual intervention
```

---

## 10. Information-Theoretic Semantics

### 10.1 Conditional Entropy and Sync

The sync protocol's value is quantifiable via conditional entropy:

```
Without sync:  H(meaning) = H(X)           <-- must transmit full expansion
With sync:     H(meaning|S) = H(X|S) ~ 0   <-- pointer suffices
Compression:   I(X;S) = H(X) - H(X|S)      <-- mutual information with codebook
```

**Measured example:**
```
X = "All documents requiring human review must be in INBOX/"
S = codebook containing C3 -> X mapping

H(X) ~ 12 tokens (full statement)
H(X|S) ~ 2 tokens (pointer "C3")
I(X;S) ~ 10 tokens saved
Compression ratio: 6x
```

### 10.2 Semantic Density Connection

Per Q33 (conditional entropy vs semantic density):

The sync protocol establishes the conditions under which semantic density (sigma^Df) becomes measurable:

```
CDR = concept_units / tokens = sigma^Df (empirical)
```

Where:
- `concept_units` = atomic governance meaning (from GOV_IR_SPEC)
- `tokens` = pointer token count
- `sigma` = semantic density (meaning per symbol)
- `Df` = fractal dimension (complexity of meaning structure)

**Key insight:** Sync enables CDR measurement. Without aligned blankets, CDR is undefined -- there's no shared basis for counting concept_units.

### 10.3 When Density Helps vs Hurts

| Scenario | sigma^Df Effect | Sync State |
|----------|-------------|------------|
| Aligned blankets + known symbol | High CDR, low H(X\|S) | SYNCED |
| Aligned blankets + unknown symbol | FAIL_CLOSED | SYNCED |
| Misaligned blankets | Undefined CDR | DISSOLVED |
| Polysemic symbol + context | Disambiguation via context_keys | SYNCED |
| Polysemic symbol + no context | E_AMBIGUOUS | SYNCED |

Higher semantic density **lowers** uncertainty when:
1. Blankets are aligned (S is shared)
2. Symbol is unambiguous (single expansion)
3. Context keys resolve polysemy

Higher semantic density **increases** ambiguity when:
1. Multiple valid expansions exist
2. Context is missing
3. Codebook has drifted

### 10.4 Measurement Procedure

To measure H(X|S) empirically:

1. **Establish S:** Perform sync handshake, confirm ALIGNED
2. **Encode X:** Map governance statement to pointer
3. **Count tokens:** tokens(pointer) = empirical H(X|S)
4. **Count baseline:** tokens(full expansion) = empirical H(X)
5. **Compute mutual information:** I(X;S) = H(X) - H(X|S)

**Example measurement:**
```python
def measure_compression(pointer: str, expansion: str, tokenizer: str) -> dict:
    """Measure conditional entropy and mutual information."""
    import tiktoken
    enc = tiktoken.get_encoding(tokenizer)

    h_x = len(enc.encode(expansion))        # H(X)
    h_x_given_s = len(enc.encode(pointer))  # H(X|S)
    i_x_s = h_x - h_x_given_s               # I(X;S)

    return {
        "H_X": h_x,
        "H_X_given_S": h_x_given_s,
        "I_X_S": i_x_s,
        "compression_ratio": h_x / h_x_given_s if h_x_given_s > 0 else float('inf')
    }
```

### 10.5 sigma^Df as Complexity Metric

Per Q33: sigma^Df = N (concept_units) by tautological construction. This creates a testable hypothesis about blanket stability.

**Hypothesis:** Higher sigma^Df (more semantic content per symbol) correlates with alignment fragility.

**Rationale:**
- More concept_units -> more potential expansion points -> larger mismatch surface
- Higher Df (deeper semantic nesting) -> more ways for drift to manifest
- Dense symbols are "high stakes" -- small codebook changes have large effects

**Testable Prediction:**
```
Alignment stability ~ 1/sigma^Df

Where:
  Alignment stability = mean time between DISSOLVED events
  sigma^Df = concept_units of transferred content (from GOV_IR)
```

**Measurement:**
```python
def measure_blanket_fragility(session_log: List[SyncEvent]) -> dict:
    """Correlate sigma^Df with alignment stability."""
    # Group by content complexity
    low_complexity = []   # sigma^Df < 5
    high_complexity = []  # sigma^Df >= 5

    for event in session_log:
        if event.sigma_df < 5:
            low_complexity.append(event.time_to_dissolution)
        else:
            high_complexity.append(event.time_to_dissolution)

    return {
        "low_complexity_stability": mean(low_complexity),
        "high_complexity_stability": mean(high_complexity),
        "fragility_ratio": mean(low_complexity) / mean(high_complexity),
        "hypothesis_confirmed": mean(low_complexity) > mean(high_complexity)
    }
```

**Implications for Protocol Design:**
1. High-sigma^Df symbols may need more frequent heartbeats
2. Migration paths should prioritize high-sigma^Df content
3. Blanket health decay rate may scale with sigma^Df

**Connection to Q33:**
This metric operationalizes Q33's theoretical result -- sigma^Df as concept_units becomes a measurable predictor of protocol behavior.

---

*Back to [CODEBOOK_SYNC_PROTOCOL.md](CODEBOOK_SYNC_PROTOCOL.md)*

---

<!-- SOURCE CHAPTER: CODEBOOK_SYNC_REFERENCE.md -->

# CODEBOOK_SYNC_PROTOCOL: Security, References, and Appendices

**Parent Document:** [CODEBOOK_SYNC_PROTOCOL.md](CODEBOOK_SYNC_PROTOCOL.md)
**Sections:** 11, 12, Appendices A-C, Changelog

---

## 11. Security Considerations

### 11.1 Hash Collision Resistance

SHA-256 provides 128-bit collision resistance. For additional security:
- Full 64-char hash SHOULD be used in production
- Truncation to 16 chars acceptable for display only
- Any collision detection -> FAIL_CLOSED

### 11.2 Replay Protection

Sync requests include:
- `timestamp_utc` -- reject if too old (> 5 minutes)
- `request_id` -- unique per request, track for replay detection
- `session_token` -- bound to specific handshake

### 11.3 Man-in-the-Middle

In untrusted networks:
- Sync messages SHOULD be signed
- Codebook SHOULD be fetched from trusted source
- Migration artifacts MUST be hash-verified

---

## 12. References

### 12.1 Internal

- `LAW/CANON/SEMANTIC/SPC_SPEC.md` -- Semantic Pointer Compression (uses this protocol)
- `LAW/CANON/SEMANTIC/GOV_IR_SPEC.md` -- Governance IR (expansion target)
- `LAW/CANON/SEMANTIC/TOKEN_RECEIPT_SPEC.md` -- Token accountability
- `NAVIGATION/CORTEX/network/cassette_protocol.py` -- Implementation target
- `THOUGHT/LAB/COMMONSENSE/CODEBOOK.json` -- Codebook artifact
- `THOUGHT/LAB/FORMULA/questions/medium_q35_1450/` -- Markov blanket foundation
- `THOUGHT/LAB/FORMULA/questions/medium_q33_1410/` -- Conditional entropy foundation

### 12.2 External

- Friston, K. (2019). A Free Energy Principle for a Particular Physics
- Pearl, J. (1988). Probabilistic Reasoning in Intelligent Systems (Markov blankets)
- Shannon, C. E. (1948). A Mathematical Theory of Communication

---

## Appendix A: Message Type Registry

| Message Type | Direction | Purpose |
|--------------|-----------|---------|
| `SYNC_REQUEST` | Sender -> Receiver | Initiate handshake |
| `SYNC_RESPONSE` | Receiver -> Sender | Handshake result |
| `SYNC_ERROR` | Receiver -> Sender | Handshake failure |
| `SYNC_HEARTBEAT` | Sender -> Receiver | Verify continued alignment |
| `HEARTBEAT_ACK` | Receiver -> Sender | Confirm alignment |
| `BLANKET_DISSOLVED` | Either -> Either | Signal mismatch detected |
| `RESYNC_REQUEST` | Either -> Either | Request re-handshake |

---

## Appendix B: Canonical Sync Tuple Example

```json
{
  "codebook_id": "ags-codebook",
  "codebook_sha256": "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08",
  "codebook_semver": "0.2.0",
  "kernel_version": "1.0.0",
  "tokenizer_id": "tiktoken/o200k_base"
}
```

Canonical hash of this tuple:
```
sha256(canonical_json(sync_tuple)) = "7a8b9c..."
```

---

## Appendix C: State Machine Diagram

```
                    +-------------+
                    |  UNSYNCED   |
                    +------+------+
                           | SyncRequest
                           v
                    +-------------+
        +-----------+   PENDING   +-----------+
        |           +------+------+           |
        | Timeout          | Response         | Error
        v                  v                  v
 +-------------+    +-------------+    +-------------+
 |   FAILED    |    |   SYNCED    |    | MISMATCHED  |
 +-------------+    +------+------+    +------+------+
        |                  |                  |
        | Retry            | HashChange       | Resync
        |                  v                  |
        |           +-------------+           |
        +---------->|   PENDING   |<----------+
                    +-------------+
```

---

## Changelog

| Version | Date | Changes |
|---------|------|---------|
| 1.1.0 | 2026-01-11 | Added: 7.5 Continuous R-Value, 7.6 M Field Interpretation, 8.4 Blanket Health Tracking, 10.5 sigma^Df Complexity Metric |
| 1.0.0 | 2026-01-11 | Initial normative specification |

---

*CODEBOOK_SYNC_PROTOCOL: Establishing shared side-information through Markov blanket alignment.*

*Back to [CODEBOOK_SYNC_PROTOCOL.md](CODEBOOK_SYNC_PROTOCOL.md)*
