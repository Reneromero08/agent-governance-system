/*
 * catos_ckr_v41.h - CatOS v4.1 Knowability Runtime (CKR v1 Compatible) C11 ABI Header.
 *
 * Implements the exact surviving-world state, anti-M=1 mode-collapse guard,
 * decoupled Posterior Evidence Gain EG(p) + Disagreement Reduction Delta_D(p) (bits),
 * order-invariant obstruction signatures, and Tenant-5 CkrInstrument provenance ABI
 * specified in The Knowability Engine & CATOS_KNOWABILITY_RUNTIME_DESIGN.md.
 *
 * Reuses ../../include/catos_plugin_abi.h read-only (zero edits to frozen v3.1).
 */
#ifndef CATOS_CKR_V41_H
#define CATOS_CKR_V41_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CKR_V41_MAX_HYPS        4U
#define CKR_V41_MAX_ACTIONS     8U
#define CKR_V41_MAX_PARENTS     4U
#define CKR_V41_TORUS_DIM       128U

typedef enum {
    CKR_DECISION_ACT                = 1,
    CKR_DECISION_PROBE_PAGE         = 2,
    CKR_DECISION_ABSTAIN_UNRESOLVED = 3,
    CKR_DECISION_ABSTAIN_CONFLICT   = 4,
    CKR_DECISION_ABSTAIN_NO_CAND    = 5
} CkrDecisionKind;

/* One surviving world hypothesis w_i = (x_i, theta_i) */
typedef struct {
    uint32_t hyp_id;
    int32_t  alive;
    int32_t  is_adversarial_rival;  /* 1 if injected by anti-M=1 mode-collapse guard */
    int32_t  action_id;             /* Canonical action index in [0..n_actions-1], -1 if unparsed */
    float    prior_prob;            /* pi_{t,i} */
    float    action_log2p;          /* log2 P_i(a*) */
    float    runnerup_log2p;        /* log2 P_i(a_2nd) */
    float    action_probs[CKR_V41_MAX_ACTIONS]; /* Normalized P_i(a) over canonical action space */
} CkrWorldHypInput;

/* Scheduler state evaluation output */
typedef struct {
    int32_t  decision;              /* CkrDecisionKind */
    int32_t  chosen_action;         /* Canonical action id if ACT, else -1 */
    int32_t  injected_rival;        /* 1 if anti-M=1 mode-collapse guard fired */
    uint32_t n_alive;
    float    s_min;                 /* Worst-case calibrated margin across alive hypotheses */
    float    disagreement_bits;     /* Prior-weighted JS_2 disagreement D_t in [0, 1] bits */
    float    w_other_mass;          /* Residual uncovered-convention hypothesis mass */
} CkrStateEval;

/* Candidate page likelihoods & post-page distributions for decoupled EG(p) + Delta_D(p) */
typedef struct {
    uint32_t page_id;
    float    p_entails[CKR_V41_MAX_HYPS];
    float    p_contradicts[CKR_V41_MAX_HYPS];
    float    p_neutral[CKR_V41_MAX_HYPS];
    float    post_action_probs[CKR_V41_MAX_HYPS * CKR_V41_MAX_ACTIONS];
} CkrPageEvidenceInput;

/* Decoupled page score output (truth/resolution ONLY -- cost never mixed!) */
typedef struct {
    uint32_t page_id;
    int32_t  accepted;              /* 1 iff EG(p) >= eps_ev && delta_d > 0 && !causes_conflict */
    int32_t  relevant;              /* 1 iff max_i (P_entails + P_contradicts) >= tau_rel */
    int32_t  causes_conflict;       /* 1 iff weighted P_contradicts >= tau_conf across surviving worlds */
    float    eg_bits;               /* World-consistency posterior gain D_KL,2(pi' || pi) in bits */
    float    delta_d_bits;          /* Disagreement reduction D_t - D_{t|p} in bits (corrected sign!) */
    float    total_score_bits;      /* EG(p) + Delta_D(p) if accepted, else 0.0 */
    float    post_priors[CKR_V41_MAX_HYPS]; /* Updated pi'_i(p) */
} CkrPageScoreOut;

/* Exported C11 symbols in plugin_ckr_sched.so */
int ckr_evaluate_state(
    const CkrWorldHypInput *hyps,
    uint32_t n_hyps,
    uint32_t n_actions,
    float w_other_mass,
    float sigma_delta,
    int32_t unchecked_convention_dep,
    int32_t pages_contradict,
    uint32_t step,
    uint32_t max_steps,
    CkrStateEval *out
);

int ckr_score_candidate_page(
    const CkrWorldHypInput *hyps,
    uint32_t n_hyps,
    uint32_t n_actions,
    const CkrPageEvidenceInput *ev,
    float gamma_neutral,
    float tau_rel,
    float tau_conf,
    float eps_ev,
    CkrPageScoreOut *out
);

/* Order-invariant pre-resolution obstruction signature on T^128 phasors: |sin((q1 - q2)/2)| */
int ckr_obstruction_sig_q15(
    const int16_t phase_w1[CKR_V41_TORUS_DIM],
    const int16_t phase_w2[CKR_V41_TORUS_DIM],
    int16_t sig_out[CKR_V41_TORUS_DIM]
);

float ckr_obstruction_sim_q15(
    const int16_t sig_a[CKR_V41_TORUS_DIM],
    const int16_t sig_b[CKR_V41_TORUS_DIM]
);

/* FIPS-180-4 SHA-256 provenance digest for Tenant-5 CkrInstrument (template + parent_ids + witness) */
int ckr_instrument_provenance_sha256(
    const char *probe_template,
    size_t template_len,
    const uint32_t *parent_ids,
    uint32_t n_parents,
    const char *witness_tag,
    size_t witness_len,
    uint8_t sha256_out[32]
);

#ifdef __cplusplus
}
#endif

#endif /* CATOS_CKR_V41_H */
