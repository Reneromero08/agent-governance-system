#include "phase_tape_common.h"

#include <stdio.h>

_Static_assert(REG_MAGIC == 0x000, "REG_MAGIC offset drift");
_Static_assert(REG_COMMAND == 0x028, "REG_COMMAND offset drift");
_Static_assert(REG_ADAPTER_STATE == 0x1c0, "REG_ADAPTER_STATE offset drift");
_Static_assert(REG_BOUNDARY_BASE == 0x200, "REG_BOUNDARY_BASE offset drift");
_Static_assert(REG_BOUNDARY_LAST == 0x278, "REG_BOUNDARY_LAST offset drift");
_Static_assert(REG_GATE_STATE == 0x280, "REG_GATE_STATE offset drift");

_Static_assert(PHASE_COMMON_STANDALONE_TWIN_QUALIFIES == 0,
               "standalone twin must never qualify");
_Static_assert(PHASE_COMMON_INTERNAL_IDEAL_SUBSTITUTION_ALLOWED == 0,
               "internal ideal substitution must remain forbidden");
_Static_assert(PHASE_COMMON_PHYSICAL_OUTPUT_ALLOWED == 0,
               "physical output must remain forbidden");

#define CHECK(condition)                                                     \
    do {                                                                     \
        if (!(condition)) {                                                  \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__,          \
                    #condition);                                             \
            return 1;                                                        \
        }                                                                    \
    } while (0)

static int test_register_map(void)
{
    CHECK(REG_MAGIC == 0x000);
    CHECK(REG_COMMAND == 0x028);
    CHECK(REG_ADAPTER_STATE == 0x1c0);
    CHECK(REG_BOUNDARY_BASE == 0x200);
    CHECK(REG_BOUNDARY_LAST == 0x278);
    CHECK(REG_GATE_STATE == 0x280);
    CHECK(REG_BOUNDARY_LAST < REG_GATE_STATE);
    return 0;
}

static int test_happy_path(void)
{
    const uint64_t digest = UINT64_C(0x0123456789abcdef);
    phase_tape_state_t state = {0};

    CHECK(phase_tape_init(&state) == PHASE_TAPE_OK);
    CHECK(state.lifecycle == PHASE_LIFE_IDLE);
    CHECK(state.generation == 0u);
    CHECK(state.exact_return_generation == 0u);
    CHECK(state.initial_digest == 0u);
    CHECK(state.final_digest == 0u);
    CHECK(!state.receipt_released);

    CHECK(phase_tape_prepare(&state, digest) == PHASE_TAPE_OK);
    CHECK(state.lifecycle == PHASE_LIFE_PREPARED);
    CHECK(state.generation == 1u);
    CHECK(state.exact_return_generation == 0u);
    CHECK(state.initial_digest == digest);
    CHECK(state.final_digest == 0u);
    CHECK(!state.receipt_released);

    CHECK(phase_tape_dispatch(&state) == PHASE_TAPE_OK);
    CHECK(state.lifecycle == PHASE_LIFE_DISPATCHED);
    CHECK(state.exact_return_generation == state.generation);
    CHECK(!state.receipt_released);

    CHECK(phase_tape_complete_return(&state, digest) == PHASE_TAPE_OK);
    CHECK(state.lifecycle == PHASE_LIFE_RETURNED);
    CHECK(state.initial_digest == digest);
    CHECK(state.final_digest == digest);
    CHECK(state.receipt_released);

    CHECK(phase_tape_ack(&state) == PHASE_TAPE_OK);
    CHECK(state.lifecycle == PHASE_LIFE_SPENT);
    CHECK(state.receipt_released);
    return 0;
}

static int test_corrupted_return(void)
{
    const uint64_t digest = UINT64_C(0xfedcba9876543210);
    phase_tape_state_t state = {0};

    CHECK(phase_tape_init(&state) == PHASE_TAPE_OK);
    CHECK(phase_tape_prepare(&state, digest) == PHASE_TAPE_OK);
    CHECK(phase_tape_dispatch(&state) == PHASE_TAPE_OK);

    CHECK(phase_tape_complete_return(&state, digest ^ UINT64_C(1)) !=
          PHASE_TAPE_OK);
    CHECK(state.lifecycle == PHASE_LIFE_SHAM);
    CHECK(state.initial_digest == 0u);
    CHECK(state.final_digest == 0u);
    CHECK(state.exact_return_generation == 0u);
    CHECK(!state.receipt_released);

    CHECK(phase_tape_ack(&state) != PHASE_TAPE_OK);
    CHECK(state.lifecycle == PHASE_LIFE_SHAM);
    CHECK(!state.receipt_released);
    return 0;
}

static int test_sanitize_dispatch(void)
{
    const uint64_t digest = UINT64_C(0x00ff00ff00ff00ff);
    phase_tape_state_t state = {0};

    CHECK(phase_tape_init(&state) == PHASE_TAPE_OK);
    CHECK(phase_tape_prepare(&state, digest) == PHASE_TAPE_OK);
    CHECK(phase_tape_dispatch(&state) == PHASE_TAPE_OK);

    phase_tape_sanitize(&state);
    CHECK(state.lifecycle == PHASE_LIFE_SHAM);
    CHECK(state.initial_digest == 0u);
    CHECK(state.final_digest == 0u);
    CHECK(state.exact_return_generation == 0u);
    CHECK(!state.receipt_released);
    return 0;
}

static int test_sanitize_returned(void)
{
    const uint64_t digest = UINT64_C(0x0011223344556677);
    phase_tape_state_t state = {0};

    CHECK(phase_tape_init(&state) == PHASE_TAPE_OK);
    CHECK(phase_tape_prepare(&state, digest) == PHASE_TAPE_OK);
    CHECK(phase_tape_dispatch(&state) == PHASE_TAPE_OK);
    CHECK(phase_tape_complete_return(&state, digest) == PHASE_TAPE_OK);
    CHECK(state.receipt_released);

    phase_tape_sanitize(&state);
    CHECK(state.lifecycle == PHASE_LIFE_SHAM);
    CHECK(state.initial_digest == 0u);
    CHECK(state.final_digest == 0u);
    CHECK(state.exact_return_generation == 0u);
    CHECK(!state.receipt_released);
    return 0;
}

static int test_invalid_transitions(void)
{
    const uint64_t digest = UINT64_C(0x1234567890abcdef);
    phase_tape_state_t s1 = {0};
    phase_tape_state_t s2 = {0};
    phase_tape_state_t s3 = {0};

    CHECK(phase_tape_init(&s1) == PHASE_TAPE_OK);
    CHECK(phase_tape_dispatch(&s1) != PHASE_TAPE_OK);
    CHECK(s1.lifecycle == PHASE_LIFE_SHAM);

    CHECK(phase_tape_init(&s2) == PHASE_TAPE_OK);
    CHECK(phase_tape_prepare(&s2, digest) == PHASE_TAPE_OK);
    CHECK(phase_tape_complete_return(&s2, digest) != PHASE_TAPE_OK);
    CHECK(s2.lifecycle == PHASE_LIFE_SHAM);

    /* Re-init on a used state must fail closed and preserve generation */
    CHECK(phase_tape_init(&s2) == PHASE_TAPE_ERROR_STATE);
    CHECK(s2.lifecycle == PHASE_LIFE_SHAM);
    CHECK(s2.generation == 1u);

    CHECK(phase_tape_init(&s3) == PHASE_TAPE_OK);
    CHECK(phase_tape_ack(&s3) != PHASE_TAPE_OK);
    CHECK(s3.lifecycle == PHASE_LIFE_SHAM);
    CHECK(!s3.receipt_released);
    return 0;
}

int main(void)
{
    CHECK(test_register_map() == 0);
    CHECK(test_happy_path() == 0);
    CHECK(test_corrupted_return() == 0);
    CHECK(test_sanitize_dispatch() == 0);
    CHECK(test_sanitize_returned() == 0);
    CHECK(test_invalid_transitions() == 0);

    printf("PHASE_TAPE_COMMON_TESTS_PASS\n");
    return 0;
}
