#ifndef CAT_CAS_QEMU_PHASE_TAPE_COMMON_H
#define CAT_CAS_QEMU_PHASE_TAPE_COMMON_H

/*
 * CAT_CAS Phase-QEMU common register and restore contract.
 *
 * This is a standalone C11 library shared by every Phase-QEMU mode.  It
 * deliberately does not include QEMU internal headers: the same frozen
 * offsets and lifecycle rules must be usable by host tests, qtest harnesses,
 * documentation generators, and device models.
 *
 * A receipt is released only after a dispatched attempt returns a digest
 * exactly equal to the prepared digest.  Reset, migration, unrealize, and
 * every invalid transition sanitize the lineage into PHASE_LIFE_SHAM and
 * clear all digest and receipt state.
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/*
 * Architecture promotion and anti-substitution gates.  These are compile-time
 * constants so a caller cannot silently promote a standalone twin, an
 * internal ideal model, or a physical output claim.
 */
#define PHASE_COMMON_STANDALONE_TWIN_QUALIFIES 0
#define PHASE_COMMON_INTERNAL_IDEAL_SUBSTITUTION_ALLOWED 0
#define PHASE_COMMON_PHYSICAL_OUTPUT_ALLOWED 0

/*
 * Frozen V11/V12/V13 common register prefix.  The names and offsets are the
 * shared guest-visible ABI.  V13 appends its gate words after REG_BOUNDARY_LAST
 * at REG_GATE_STATE = 0x280.
 */
enum PhaseCommonRegister {
    REG_MAGIC = 0x000,
    REG_ABI = 0x004,
    REG_BACKEND = 0x008,
    REG_CAPABILITIES_LO = 0x00c,
    REG_STATUS_LO = 0x010,
    REG_ERROR = 0x014,
    REG_GENERATION = 0x018,
    REG_EXACT_RETURN_GENERATION = 0x01c,
    REG_ARG0 = 0x020,
    REG_ARG1 = 0x024,
    REG_COMMAND = 0x028,
    REG_LIFECYCLE = 0x02c,
    REG_VIRTUAL_CYCLES = 0x030,
    REG_BOUNDARY_COMMIT_COOKIE = 0x040,
    REG_RESOURCE_STATE_CELLS = 0x048,
    REG_RESOURCE_SCRATCH_CELLS = 0x04c,
    REG_RESOURCE_QUERY_APPLICATIONS = 0x050,
    REG_RESOURCE_RETURN_CHECKS = 0x058,
    REG_RESOURCE_ENVIRONMENT_OPS = 0x060,
    REG_RESOURCE_PEAK_BITS = 0x068,
    REG_REQUEST_OWNER = 0x070,
    REG_REQUEST_PROGRAM = 0x074,
    REG_REQUEST_GENERATION = 0x078,
    REG_DESCRIPTOR_INDEX = 0x07c,
    REG_DESCRIPTOR_WORD = 0x080,
    REG_DESCRIPTOR_LENGTH = 0x084,
    REG_BOUNDARY_SCHEMA = 0x088,
    REG_DESCRIPTOR_FINGERPRINT = 0x090,
    REG_FAULT_MODE = 0x098,
    REG_CAPABILITIES_HI = 0x0a0,
    REG_STATUS_HI = 0x0a4,
    REG_PRIVATE_QUERY_SLOTS = 0x0a8,
    REG_PRIVATE_READY_MASK = 0x0ac,
    REG_RETURN_CLASS = 0x0b0,
    REG_BOUNDARY_LENGTH = 0x0b4,
    REG_ALLOCATION_ID_LO = 0x0b8,
    REG_ALLOCATION_ID_HI = 0x0c0,
    REG_CUSTODY_EPOCH = 0x0c8,
    REG_PREPARATION_RECEIPT_LO = 0x0d0,
    REG_PREPARATION_RECEIPT_HI = 0x0d8,
    REG_RETURN_RECEIPT_LO = 0x0e0,
    REG_RETURN_RECEIPT_HI = 0x0e8,
    REG_RESOURCE_SECRET_STORAGE_BITS = 0x0f0,
    REG_RESOURCE_CONTROL_WORDS = 0x0f8,
    REG_RESOURCE_PREPARATION_OPS = 0x100,
    REG_RESOURCE_CERTIFICATION_OPS = 0x108,
    REG_RESOURCE_LOGICAL_QUERIES = 0x110,
    REG_RESOURCE_DURATION_FS = 0x118,
    REG_RESOURCE_PORT_BANDWIDTH_HZ = 0x120,
    REG_RESOURCE_ACTION_Q40_RAD = 0x128,
    REG_RESOURCE_MEAN_ENERGY_ATTOJ = 0x130,
    REG_RESOURCE_LOSS_Q63 = 0x138,
    REG_RESOURCE_DEPHASING_Q63 = 0x140,
    REG_RESOURCE_ENV_HISTORY_CELLS = 0x148,
    REG_RESOURCE_CUSTODY_TRANSITIONS = 0x150,
    REG_RESOURCE_REUSE_COUNT = 0x158,
    REG_RESOURCE_DISCARDED_TRIALS = 0x160,
    REG_RESOURCE_OUTPUT_HOLD_FS = 0x168,
    REG_RESOURCE_MAINTENANCE_OPS = 0x170,
    REG_RESOURCE_PRECISION_BITS = 0x178,
    REG_RESOURCE_SCHEMA = 0x180,
    REG_RESOURCE_DIGEST_LO = 0x188,
    REG_RESOURCE_DIGEST_HI = 0x190,
    REG_RESOURCE_COMPILER_OPS = 0x198,
    REG_RESOURCE_CONTROLLER_OPS = 0x1a0,
    REG_RESOURCE_CONSTRUCTION_OPS = 0x1a8,
    REG_RESOURCE_SECRET_ENTROPY_BITS = 0x1b0,
    REG_RESOURCE_CARRIER_PHOTON_NUMBER = 0x1b8,
    REG_ADAPTER_STATE = 0x1c0,
    REG_ADAPTER_AUTH_ACCEPTED = 0x1c8,
    REG_ADAPTER_AUTH_REJECTED = 0x1d0,
    REG_ADAPTER_DISPATCHES = 0x1d8,
    REG_ADAPTER_COMPLETIONS = 0x1e0,
    REG_ADAPTER_CANCELS = 0x1e8,
    REG_ADAPTER_VIRTUAL_TICK = 0x1f0,
    REG_ADAPTER_DEADLINE_TICK = 0x1f8,
    REG_BOUNDARY_BASE = 0x200,
    REG_BOUNDARY_LAST = 0x278,

    REG_GATE_STATE = 0x280,
};

enum PhaseTapeLifecycle {
    PHASE_LIFE_IDLE = 0,
    PHASE_LIFE_PREPARED = 1,
    PHASE_LIFE_DISPATCHED = 2,
    PHASE_LIFE_RETURNED = 3,
    PHASE_LIFE_SPENT = 4,
    PHASE_LIFE_SHAM = 5,
};

enum PhaseTapeStatus {
    PHASE_TAPE_OK = 0,
    PHASE_TAPE_ERROR_NULL = -1,
    PHASE_TAPE_ERROR_STATE = -2,
    PHASE_TAPE_ERROR_DIGEST = -3,
};

#define PHASE_TAPE_INIT_MAGIC 0x5054494du /* PTIM */

typedef struct phase_tape_state {
    uint32_t init_magic;
    enum PhaseTapeLifecycle lifecycle;
    uint64_t generation;
    uint64_t exact_return_generation;
    uint64_t initial_digest;
    uint64_t final_digest;
    bool receipt_released;
} phase_tape_state_t;

/*
 * Force the lineage into SHAM.  The generation counter is preserved so a
 * reset or migration cannot silently rewind replay protection.
 */
static inline void phase_tape_sanitize(phase_tape_state_t *state)
{
    if (state == NULL) {
        return;
    }
    state->lifecycle = PHASE_LIFE_SHAM;
    state->exact_return_generation = 0u;
    state->initial_digest = 0u;
    state->final_digest = 0u;
    state->receipt_released = false;
}

static inline int phase_tape_fail(phase_tape_state_t *state, int status)
{
    if (state != NULL) {
        phase_tape_sanitize(state);
    }
    return status;
}

static inline int phase_tape_init(phase_tape_state_t *state)
{
    if (state == NULL) {
        return PHASE_TAPE_ERROR_NULL;
    }
    /* Refuse re-init on an already-initialized active/used state so callers
     * cannot silently rewind monotone generation replay protection. */
    if (state->init_magic == PHASE_TAPE_INIT_MAGIC && state->generation > 0u) {
        return phase_tape_fail(state, PHASE_TAPE_ERROR_STATE);
    }
    state->init_magic = PHASE_TAPE_INIT_MAGIC;
    state->lifecycle = PHASE_LIFE_IDLE;
    state->generation = 0u;
    state->exact_return_generation = 0u;
    state->initial_digest = 0u;
    state->final_digest = 0u;
    state->receipt_released = false;
    return PHASE_TAPE_OK;
}

/*
 * IDLE or SPENT -> PREPARED.  Reuse after SPENT starts a fresh generation.
 */
static inline int phase_tape_prepare(phase_tape_state_t *state,
                                     uint64_t initial_digest)
{
    if (state == NULL) {
        return PHASE_TAPE_ERROR_NULL;
    }
    if (state->lifecycle != PHASE_LIFE_IDLE &&
        state->lifecycle != PHASE_LIFE_SPENT) {
        return phase_tape_fail(state, PHASE_TAPE_ERROR_STATE);
    }
    if (state->generation == UINT64_MAX) {
        return phase_tape_fail(state, PHASE_TAPE_ERROR_STATE);
    }
    state->generation += 1u;
    state->exact_return_generation = 0u;
    state->initial_digest = initial_digest;
    state->final_digest = 0u;
    state->receipt_released = false;
    state->lifecycle = PHASE_LIFE_PREPARED;
    return PHASE_TAPE_OK;
}

/*
 * PREPARED -> DISPATCHED.  The exact return generation is latched here.
 */
static inline int phase_tape_dispatch(phase_tape_state_t *state)
{
    if (state == NULL) {
        return PHASE_TAPE_ERROR_NULL;
    }
    if (state->lifecycle != PHASE_LIFE_PREPARED) {
        return phase_tape_fail(state, PHASE_TAPE_ERROR_STATE);
    }
    state->exact_return_generation = state->generation;
    state->final_digest = 0u;
    state->receipt_released = false;
    state->lifecycle = PHASE_LIFE_DISPATCHED;
    return PHASE_TAPE_OK;
}

/*
 * DISPATCHED -> RETURNED only when the final digest exactly equals the
 * initial digest and the return generation matches the dispatched generation.
 * Any mismatch sanitizes the lineage and refuses the receipt.
 */
static inline int phase_tape_complete_return(phase_tape_state_t *state,
                                             uint64_t final_digest)
{
    if (state == NULL) {
        return PHASE_TAPE_ERROR_NULL;
    }
    if (state->lifecycle != PHASE_LIFE_DISPATCHED) {
        return phase_tape_fail(state, PHASE_TAPE_ERROR_STATE);
    }
    if (state->exact_return_generation != state->generation) {
        return phase_tape_fail(state, PHASE_TAPE_ERROR_STATE);
    }
    if (final_digest != state->initial_digest) {
        return phase_tape_fail(state, PHASE_TAPE_ERROR_DIGEST);
    }
    state->final_digest = final_digest;
    state->receipt_released = true;
    state->lifecycle = PHASE_LIFE_RETURNED;
    return PHASE_TAPE_OK;
}

/*
 * RETURNED -> SPENT.  Acknowledgement is the only ordinary transition that
 * consumes a released receipt.
 */
static inline int phase_tape_ack(phase_tape_state_t *state)
{
    if (state == NULL) {
        return PHASE_TAPE_ERROR_NULL;
    }
    if (state->lifecycle != PHASE_LIFE_RETURNED ||
        !state->receipt_released) {
        return phase_tape_fail(state, PHASE_TAPE_ERROR_STATE);
    }
    state->lifecycle = PHASE_LIFE_SPENT;
    return PHASE_TAPE_OK;
}

#endif /* CAT_CAS_QEMU_PHASE_TAPE_COMMON_H */
