/*
 * plugin_ckr_sched.c - CatOS v4.1 Dynamic Zero-AVX Plugin #8 (CKR v1 Knowability Scheduler).
 *
 * Implements the exact red-team-hardened Knowability Engine scheduler equations from
 * CATOS_KNOWABILITY_RUNTIME_DESIGN.md & The Knowability Engine:
 *   1. Surviving-world set C_t + residual uncovered-convention mass w_other.
 *   2. Strict Anti-Mode-Collapse rule: M=1 singleton is NEVER allowed to early-ACT;
 *      forces adversarial/convention rival injection and verification probing.
 *   3. Shared-action shortcut: worst-case S_min > 1.0 over calibrated sigma_Delta
 *      with zero unchecked convention/revision dependencies.
 *   4. Decoupled Evidence Gain EG(p) = D_KL,2(pi' || pi) * 1[relevant] + corrected-sign
 *      Disagreement Reduction Delta_D(p) = D_t - D_{t|p} (all in bits, zero cost mixing!).
 *   5. Order-invariant T^128 obstruction signature & SHA-256 Tenant-5 instrument provenance.
 *
 * Compile (strict zero-AVX/BMI C11):
 *   gcc -O3 -std=c11 -march=x86-64 -mno-avx -mno-avx2 -mno-bmi -mno-bmi2 \
 *       -Wall -Wextra -Werror -fPIC -shared plugin_ckr_sched.c -lm -o plugin_ckr_sched.so
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../../include/catos_plugin_abi.h"
#include "../include/catos_ckr_v41.h"

#define CKR_PI   3.14159265358979323846
#define CKR_EPS  1e-9

/* ============================================================================
 * 1. Self-Contained FIPS-180-4 SHA-256 (Provenance Digest for Tenant-5 Bank)
 * ========================================================================== */
typedef struct {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t  data[64];
    size_t   datalen;
} CkrShaCtx;

static const uint32_t CKR_SHA_K[64] = {
    0x428a2f98U,0x71374491U,0xb5c0fbcfU,0xe9b5dba5U,0x3956c25bU,0x59f111f1U,0x923f82a4U,0xab1c5ed5U,
    0xd807aa98U,0x12835b01U,0x243185beU,0x550c7dc3U,0x72be5d74U,0x80deb1feU,0x9bdc06a7U,0xc19bf174U,
    0xe49b69c1U,0xefbe4786U,0x0fc19dc6U,0x240ca1ccU,0x2de92c6fU,0x4a7484aaU,0x5cb0a9dcU,0x76f988daU,
    0x983e5152U,0xa831c66dU,0xb00327c8U,0xbf597fc7U,0xc6e00bf3U,0xd5a79147U,0x06ca6351U,0x14292967U,
    0x27b70a85U,0x2e1b2138U,0x4d2c6dfcU,0x53380d13U,0x650a7354U,0x766a0abbU,0x81c2c92eU,0x92722c85U,
    0xa2bfe8a1U,0xa81a664bU,0xc24b8b70U,0xc76c51a3U,0xd192e819U,0xd6990624U,0xf40e3585U,0x106aa070U,
    0x19a4c116U,0x1e376c08U,0x2748774cU,0x34b0bcb5U,0x391c0cb3U,0x4ed8aa4aU,0x5b9cca4fU,0x682e6ff3U,
    0x748f82eeU,0x78a5636fU,0x84c87814U,0x8cc70208U,0x90befffaU,0xa4506cebU,0xbef9a3f7U,0xc67178f2U
};

static inline uint32_t ckr_rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32U - n));
}

static void ckr_sha_transform(CkrShaCtx *ctx, const uint8_t blk[64]) {
    uint32_t m[64];
    for (uint32_t i = 0; i < 16U; i++) {
        m[i] = ((uint32_t)blk[i * 4U] << 24) | ((uint32_t)blk[i * 4U + 1U] << 16) |
               ((uint32_t)blk[i * 4U + 2U] << 8) | (uint32_t)blk[i * 4U + 3U];
    }
    for (uint32_t i = 16U; i < 64U; i++) {
        uint32_t s0 = ckr_rotr32(m[i - 15U], 7U) ^ ckr_rotr32(m[i - 15U], 18U) ^ (m[i - 15U] >> 3U);
        uint32_t s1 = ckr_rotr32(m[i - 2U], 17U) ^ ckr_rotr32(m[i - 2U], 19U) ^ (m[i - 2U] >> 10U);
        m[i] = m[i - 16U] + s0 + m[i - 7U] + s1;
    }
    uint32_t a = ctx->state[0], b = ctx->state[1], c = ctx->state[2], d = ctx->state[3];
    uint32_t e = ctx->state[4], f = ctx->state[5], g = ctx->state[6], h = ctx->state[7];
    for (uint32_t i = 0; i < 64U; i++) {
        uint32_t S1 = ckr_rotr32(e, 6U) ^ ckr_rotr32(e, 11U) ^ ckr_rotr32(e, 25U);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + CKR_SHA_K[i] + m[i];
        uint32_t S0 = ckr_rotr32(a, 2U) ^ ckr_rotr32(a, 13U) ^ ckr_rotr32(a, 22U);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    ctx->state[0] += a; ctx->state[1] += b; ctx->state[2] += c; ctx->state[3] += d;
    ctx->state[4] += e; ctx->state[5] += f; ctx->state[6] += g; ctx->state[7] += h;
}

static void ckr_sha_init(CkrShaCtx *ctx) {
    ctx->datalen = 0ULL;
    ctx->bitlen = 0ULL;
    ctx->state[0] = 0x6a09e667U; ctx->state[1] = 0xbb67ae85U;
    ctx->state[2] = 0x3c6ef372U; ctx->state[3] = 0xa54ff53aU;
    ctx->state[4] = 0x510e527fU; ctx->state[5] = 0x9b05688cU;
    ctx->state[6] = 0x1f83d9abU; ctx->state[7] = 0x5be0cd19U;
}

static void ckr_sha_update(CkrShaCtx *ctx, const uint8_t *buf, size_t len) {
    for (size_t i = 0; i < len; i++) {
        ctx->data[ctx->datalen++] = buf[i];
        if (ctx->datalen == 64ULL) {
            ckr_sha_transform(ctx, ctx->data);
            ctx->bitlen += 512ULL;
            ctx->datalen = 0ULL;
        }
    }
}

static void ckr_sha_final(CkrShaCtx *ctx, uint8_t out[32]) {
    size_t i = ctx->datalen;
    ctx->bitlen += (uint64_t)ctx->datalen * 8ULL;
    ctx->data[i++] = 0x80U;
    if (i > 56ULL) {
        while (i < 64ULL) ctx->data[i++] = 0U;
        ckr_sha_transform(ctx, ctx->data);
        i = 0ULL;
    }
    while (i < 56ULL) ctx->data[i++] = 0U;
    for (int j = 0; j < 8; j++) {
        ctx->data[56 + j] = (uint8_t)((ctx->bitlen >> (56 - j * 8)) & 0xFFULL);
    }
    ckr_sha_transform(ctx, ctx->data);
    for (uint32_t w = 0; w < 8U; w++) {
        out[w * 4U]     = (uint8_t)((ctx->state[w] >> 24) & 0xFFU);
        out[w * 4U + 1] = (uint8_t)((ctx->state[w] >> 16) & 0xFFU);
        out[w * 4U + 2] = (uint8_t)((ctx->state[w] >> 8) & 0xFFU);
        out[w * 4U + 3] = (uint8_t)(ctx->state[w] & 0xFFU);
    }
}

/* ============================================================================
 * 2. Exact Information-Theoretic Helpers (Log Base 2, Bits)
 * ========================================================================== */
static double ckr_js2_bits(const float *p, const float *q, uint32_t n_actions) {
    double sum_p = 0.0, sum_q = 0.0;
    for (uint32_t a = 0; a < n_actions; a++) {
        sum_p += (p[a] > 0.0f) ? (double)p[a] : 0.0;
        sum_q += (q[a] > 0.0f) ? (double)q[a] : 0.0;
    }
    if (sum_p <= CKR_EPS || sum_q <= CKR_EPS) return 0.0;

    double kl_pm = 0.0, kl_qm = 0.0;
    for (uint32_t a = 0; a < n_actions; a++) {
        double pa = ((p[a] > 0.0f) ? (double)p[a] : 0.0) / sum_p;
        double qa = ((q[a] > 0.0f) ? (double)q[a] : 0.0) / sum_q;
        double ma = 0.5 * (pa + qa);
        if (pa > CKR_EPS && ma > CKR_EPS) kl_pm += pa * log2(pa / ma);
        if (qa > CKR_EPS && ma > CKR_EPS) kl_qm += qa * log2(qa / ma);
    }
    double js = 0.5 * (kl_pm + kl_qm);
    if (js < 0.0) js = 0.0;
    if (js > 1.0) js = 1.0;
    return js;
}

static double ckr_kl2_bits(const double *p, const double *q, uint32_t n) {
    double acc = 0.0;
    for (uint32_t i = 0; i < n; i++) {
        if (p[i] > CKR_EPS) {
            double qi = (q[i] > CKR_EPS) ? q[i] : CKR_EPS;
            acc += p[i] * log2(p[i] / qi);
        }
    }
    return (acc < 0.0) ? 0.0 : acc;
}

static double ckr_prior_weighted_disagreement(
    const double *priors,
    const float *action_probs_flat,
    const int32_t *alive_flags,
    uint32_t n_hyps,
    uint32_t n_actions
) {
    double d_bits = 0.0;
    for (uint32_t i = 0; i < n_hyps; i++) {
        if (!alive_flags[i] || priors[i] <= CKR_EPS) continue;
        for (uint32_t j = i + 1U; j < n_hyps; j++) {
            if (!alive_flags[j] || priors[j] <= CKR_EPS) continue;
            double js = ckr_js2_bits(
                action_probs_flat + (size_t)i * CKR_V41_MAX_ACTIONS,
                action_probs_flat + (size_t)j * CKR_V41_MAX_ACTIONS,
                n_actions
            );
            d_bits += priors[i] * priors[j] * js;
        }
    }
    return d_bits;
}

/* ============================================================================
 * 3. Core Knowability Engine Scheduler (Section 2.2 & 2.3)
 * ========================================================================== */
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
) {
    if (!out || n_hyps > CKR_V41_MAX_HYPS || n_actions == 0U || n_actions > CKR_V41_MAX_ACTIONS) {
        return -1;
    }
    if (sigma_delta <= 1e-6f) sigma_delta = 0.25f;
    memset(out, 0, sizeof(*out));
    out->chosen_action = -1;
    out->w_other_mass = (w_other_mass < 0.0f) ? 0.0f : (w_other_mass > 1.0f ? 1.0f : w_other_mass);

    /* Explicit contradiction across loaded fresh pages -> immediate ABSTAIN_CONFLICT! */
    if (pages_contradict) {
        out->decision = CKR_DECISION_ABSTAIN_CONFLICT;
        return 0;
    }

    uint32_t alive_cnt = 0U;
    int32_t first_act = -1;
    int unanimous = 1;
    double s_min = 1e9;
    double priors[CKR_V41_MAX_HYPS];
    int32_t alive_flags[CKR_V41_MAX_HYPS];
    float probs_flat[CKR_V41_MAX_HYPS * CKR_V41_MAX_ACTIONS];
    memset(priors, 0, sizeof(priors));
    memset(alive_flags, 0, sizeof(alive_flags));
    memset(probs_flat, 0, sizeof(probs_flat));

    double psum = 0.0;
    for (uint32_t i = 0; i < n_hyps; i++) {
        if (!hyps || !hyps[i].alive || hyps[i].action_id < 0) continue;
        alive_flags[i] = 1;
        alive_cnt++;
        double pi = (hyps[i].prior_prob > 0.0f) ? (double)hyps[i].prior_prob : 0.0;
        priors[i] = pi;
        psum += pi;
        memcpy(probs_flat + (size_t)i * CKR_V41_MAX_ACTIONS, hyps[i].action_probs, CKR_V41_MAX_ACTIONS * sizeof(float));

        if (first_act < 0) first_act = hyps[i].action_id;
        else if (hyps[i].action_id != first_act) unanimous = 0;

        double margin = ((double)hyps[i].action_log2p - (double)hyps[i].runnerup_log2p) / (double)sigma_delta;
        if (margin < s_min) s_min = margin;
    }
    out->n_alive = alive_cnt;

    /* Rule 1: M == 0 -> no valid surviving world */
    if (alive_cnt == 0U) {
        out->decision = CKR_DECISION_ABSTAIN_UNRESOLVED;
        out->s_min = 0.0f;
        return 0;
    }

    if (psum > CKR_EPS) {
        for (uint32_t i = 0; i < n_hyps; i++) priors[i] /= psum;
    } else {
        for (uint32_t i = 0; i < n_hyps; i++) if (alive_flags[i]) priors[i] = 1.0 / (double)alive_cnt;
    }
    out->s_min = (float)s_min;
    out->disagreement_bits = (float)ckr_prior_weighted_disagreement(priors, probs_flat, alive_flags, n_hyps, n_actions);

    /* Rule 2: M == 1 (Singleton Mode Collapse) -- FORBIDDEN to early-ACT! */
    if (alive_cnt == 1U) {
        out->injected_rival = 1;
        if (step < max_steps) {
            out->decision = CKR_DECISION_PROBE_PAGE;
        } else {
            out->decision = CKR_DECISION_ABSTAIN_UNRESOLVED;
        }
        return 0;
    }

    /* Rule 3: M >= 2, unanimous canonical action a* (Shared-Action Shortcut!) */
    if (unanimous) {
        /* Guard against high uncovered-convention residual mass or unchecked convention dep */
        if (s_min > 1.0 && !unchecked_convention_dep && out->w_other_mass < 0.35f) {
            out->decision = CKR_DECISION_ACT;
            out->chosen_action = first_act;
        } else if (step < max_steps) {
            out->decision = CKR_DECISION_PROBE_PAGE;
        } else {
            out->decision = CKR_DECISION_ABSTAIN_UNRESOLVED;
        }
        return 0;
    }

    /* Rule 4: M >= 2, alive hypotheses disagree on canonical action */
    if (step < max_steps) {
        out->decision = CKR_DECISION_PROBE_PAGE;
    } else {
        out->decision = CKR_DECISION_ABSTAIN_UNRESOLVED;
    }
    return 0;
}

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
) {
    if (!hyps || !ev || !out || n_hyps == 0U || n_hyps > CKR_V41_MAX_HYPS || n_actions == 0U || n_actions > CKR_V41_MAX_ACTIONS) {
        return -1;
    }
    if (gamma_neutral <= 1e-6f) gamma_neutral = 0.08f;
    memset(out, 0, sizeof(*out));
    out->page_id = ev->page_id;

    double pi_pre[CKR_V41_MAX_HYPS];
    double pi_post[CKR_V41_MAX_HYPS];
    int32_t alive_flags[CKR_V41_MAX_HYPS];
    float pre_probs[CKR_V41_MAX_HYPS * CKR_V41_MAX_ACTIONS];
    memset(pi_pre, 0, sizeof(pi_pre));
    memset(pi_post, 0, sizeof(pi_post));
    memset(alive_flags, 0, sizeof(alive_flags));
    memset(pre_probs, 0, sizeof(pre_probs));

    double psum = 0.0;
    uint32_t n_alive = 0U;
    for (uint32_t i = 0; i < n_hyps; i++) {
        if (!hyps[i].alive) continue;
        alive_flags[i] = 1;
        n_alive++;
        pi_pre[i] = (hyps[i].prior_prob > 0.0f) ? (double)hyps[i].prior_prob : 0.0;
        psum += pi_pre[i];
        memcpy(pre_probs + (size_t)i * CKR_V41_MAX_ACTIONS, hyps[i].action_probs, CKR_V41_MAX_ACTIONS * sizeof(float));
    }
    if (n_alive == 0U) return 0;
    if (psum > CKR_EPS) {
        for (uint32_t i = 0; i < n_hyps; i++) pi_pre[i] /= psum;
    } else {
        for (uint32_t i = 0; i < n_hyps; i++) if (alive_flags[i]) pi_pre[i] = 1.0 / (double)n_alive;
    }

    /* Compute relevance indicator & all-world contradiction detector */
    double max_rel = 0.0;
    double weighted_contra = 0.0;
    double post_sum = 0.0;
    for (uint32_t i = 0; i < n_hyps; i++) {
        if (!alive_flags[i]) continue;
        double pe = (ev->p_entails[i] > 0.0f) ? (double)ev->p_entails[i] : 0.0;
        double pc = (ev->p_contradicts[i] > 0.0f) ? (double)ev->p_contradicts[i] : 0.0;
        double pn = (ev->p_neutral[i] > 0.0f) ? (double)ev->p_neutral[i] : 0.0;
        double rel_i = pe + pc;
        if (rel_i > max_rel) max_rel = rel_i;
        weighted_contra += pi_pre[i] * pc;

        /* Exact Section 2.3 posterior update:
         *   pi'_i(p) propto pi_i * (P(ENTAILS) + gamma * P(NEUTRAL)) / (P(CONTRADICTS) + gamma) */
        double lr = (pe + (double)gamma_neutral * pn) / (pc + (double)gamma_neutral);
        if (lr < 1e-6) lr = 1e-6;
        pi_post[i] = pi_pre[i] * lr;
        post_sum += pi_post[i];
    }

    if (post_sum > CKR_EPS) {
        for (uint32_t i = 0; i < n_hyps; i++) pi_post[i] /= post_sum;
    } else {
        for (uint32_t i = 0; i < n_hyps; i++) pi_post[i] = pi_pre[i];
    }
    for (uint32_t i = 0; i < n_hyps; i++) out->post_priors[i] = (float)pi_post[i];

    int relevant = (max_rel >= (double)tau_rel) ? 1 : 0;
    int causes_conflict = (weighted_contra >= (double)tau_conf) ? 1 : 0;
    out->relevant = relevant;
    out->causes_conflict = causes_conflict;

    /* 1. Evidence Gain EG(p) = D_KL,2(pi'(p) || pi_t) * 1[relevant] */
    double eg = relevant ? ckr_kl2_bits(pi_post, pi_pre, n_hyps) : 0.0;

    /* 2. Disagreement Reduction Delta_D(p) = D_t - D_{t|p} (CORRECTED SIGN!) */
    double d_pre = ckr_prior_weighted_disagreement(pi_pre, pre_probs, alive_flags, n_hyps, n_actions);
    double d_post = ckr_prior_weighted_disagreement(pi_post, ev->post_action_probs, alive_flags, n_hyps, n_actions);
    double delta_d = d_pre - d_post;

    out->eg_bits = (float)eg;
    out->delta_d_bits = (float)delta_d;

    /* 3. Two-condition truth-only selection (cost NEVER mixed into Score(p)!) */
    if (!causes_conflict && relevant && eg >= (double)eps_ev && delta_d > 0.0) {
        out->accepted = 1;
        out->total_score_bits = (float)(eg + delta_d);
    } else {
        out->accepted = 0;
        out->total_score_bits = 0.0f;
    }
    return 0;
}

/* ============================================================================
 * 4. Order-Invariant Obstruction Signature & SHA-256 Instrument Provenance
 * ========================================================================== */
int ckr_obstruction_sig_q15(
    const int16_t phase_w1[CKR_V41_TORUS_DIM],
    const int16_t phase_w2[CKR_V41_TORUS_DIM],
    int16_t sig_out[CKR_V41_TORUS_DIM]
) {
    if (!phase_w1 || !phase_w2 || !sig_out) return -1;
    /* Symmetric circular phase distance |sin((th1 - th2)/2)| in [0, 1] -> invariant to w1<->w2! */
    for (uint32_t k = 0; k < CKR_V41_TORUS_DIM; k++) {
        double a = ((double)phase_w1[k]) * (CKR_PI / 32767.0);
        double b = ((double)phase_w2[k]) * (CKR_PI / 32767.0);
        double dist = fabs(sin(0.5 * (a - b)));
        double q = dist * 32767.0;
        if (q > 32767.0) q = 32767.0;
        sig_out[k] = (int16_t)llround(q);
    }
    return 0;
}

float ckr_obstruction_sim_q15(
    const int16_t sig_a[CKR_V41_TORUS_DIM],
    const int16_t sig_b[CKR_V41_TORUS_DIM]
) {
    if (!sig_a || !sig_b) return 0.0f;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (uint32_t k = 0; k < CKR_V41_TORUS_DIM; k++) {
        double a = (double)sig_a[k] / 32767.0;
        double b = (double)sig_b[k] / 32767.0;
        dot += a * b;
        na += a * a;
        nb += b * b;
    }
    if (na <= CKR_EPS || nb <= CKR_EPS) return 0.0f;
    return (float)(dot / sqrt(na * nb));
}

int ckr_instrument_provenance_sha256(
    const char *probe_template,
    size_t template_len,
    const uint32_t *parent_ids,
    uint32_t n_parents,
    const char *witness_tag,
    size_t witness_len,
    uint8_t sha256_out[32]
) {
    if (!sha256_out || n_parents > CKR_V41_MAX_PARENTS) return -1;
    CkrShaCtx ctx;
    ckr_sha_init(&ctx);
    ckr_sha_update(&ctx, (const uint8_t *)"CKR_INST_V41|", 13ULL);
    if (probe_template && template_len > 0ULL) {
        ckr_sha_update(&ctx, (const uint8_t *)probe_template, template_len);
    }
    ckr_sha_update(&ctx, (const uint8_t *)"|PARENTS|", 9ULL);
    for (uint32_t i = 0; i < n_parents; i++) {
        uint32_t pid = parent_ids ? parent_ids[i] : 0U;
        uint8_t le[4] = {
            (uint8_t)(pid & 0xFFU),
            (uint8_t)((pid >> 8) & 0xFFU),
            (uint8_t)((pid >> 16) & 0xFFU),
            (uint8_t)((pid >> 24) & 0xFFU),
        };
        ckr_sha_update(&ctx, le, 4ULL);
    }
    ckr_sha_update(&ctx, (const uint8_t *)"|WIT|", 5ULL);
    if (witness_tag && witness_len > 0ULL) {
        ckr_sha_update(&ctx, (const uint8_t *)witness_tag, witness_len);
    }
    ckr_sha_final(&ctx, sha256_out);
    return 0;
}

/* ============================================================================
 * 5. CatOS Plugin ABI v1 Descriptor & Mandatory Adversarial Self-Test (CKR-G0)
 * ========================================================================== */
static int ckr_plugin_exec(CatosPluginCall *c) {
    if (!c) return -1;
    if (c->param3 == 0U) {
        /* Compute order-invariant obstruction signature: in_buf = [2 * 128 * int16], out_buf = [128 * int16] */
        if (!c->in_buf || !c->out_buf ||
            c->in_bytes < 2ULL * CKR_V41_TORUS_DIM * sizeof(int16_t) ||
            c->out_bytes < CKR_V41_TORUS_DIM * sizeof(int16_t)) return -1;
        const int16_t *p1 = (const int16_t *)c->in_buf;
        const int16_t *p2 = p1 + CKR_V41_TORUS_DIM;
        return ckr_obstruction_sig_q15(p1, p2, (int16_t *)c->out_buf);
    }
    return -1;
}

static int ckr_plugin_selftest(char *json_out, size_t json_cap) {
    /* Test 1: Anti-M=1 mode-collapse guard MUST refuse ACT and inject rival */
    CkrWorldHypInput h1[1];
    memset(h1, 0, sizeof(h1));
    h1[0].hyp_id = 0; h1[0].alive = 1; h1[0].action_id = 0; h1[0].prior_prob = 1.0f;
    h1[0].action_log2p = -0.01f; h1[0].runnerup_log2p = -8.0f;
    h1[0].action_probs[0] = 0.99f; h1[0].action_probs[1] = 0.01f;
    CkrStateEval ev_m1;
    ckr_evaluate_state(h1, 1U, 2U, 0.05f, 0.25f, 0, 0, 0U, 4U, &ev_m1);
    int m1_blocked = (ev_m1.decision == CKR_DECISION_PROBE_PAGE && ev_m1.injected_rival == 1);

    /* Test 2: Shared-action shortcut with M=2 genuinely distinct worlds */
    CkrWorldHypInput h2[2];
    memset(h2, 0, sizeof(h2));
    h2[0].hyp_id = 0; h2[0].alive = 1; h2[0].action_id = 0; h2[0].prior_prob = 0.5f;
    h2[0].action_log2p = -0.1f; h2[0].runnerup_log2p = -2.0f;
    h2[0].action_probs[0] = 0.92f; h2[0].action_probs[1] = 0.08f;
    h2[1].hyp_id = 1; h2[1].alive = 1; h2[1].action_id = 0; h2[1].prior_prob = 0.5f;
    h2[1].action_log2p = -0.2f; h2[1].runnerup_log2p = -1.8f;
    h2[1].action_probs[0] = 0.88f; h2[1].action_probs[1] = 0.12f;
    CkrStateEval ev_shared, ev_uncheck;
    ckr_evaluate_state(h2, 2U, 2U, 0.05f, 0.25f, 0, 0, 1U, 4U, &ev_shared);
    ckr_evaluate_state(h2, 2U, 2U, 0.05f, 0.25f, 1, 0, 0U, 4U, &ev_uncheck);
    int shared_ok = (ev_shared.decision == CKR_DECISION_ACT && ev_shared.chosen_action == 0 &&
                     ev_uncheck.decision == CKR_DECISION_PROBE_PAGE);

    /* Test 3: Competing worlds w0 (action 0) vs w1 (action 1) + Adversarial Negative Controls on Score(p) */
    CkrWorldHypInput split[2];
    memset(split, 0, sizeof(split));
    split[0].hyp_id = 0; split[0].alive = 1; split[0].action_id = 0; split[0].prior_prob = 0.5f;
    split[0].action_probs[0] = 0.90f; split[0].action_probs[1] = 0.10f;
    split[1].hyp_id = 1; split[1].alive = 1; split[1].action_id = 1; split[1].prior_prob = 0.5f;
    split[1].action_probs[0] = 0.10f; split[1].action_probs[1] = 0.90f;

    /* (a) Neutral page -> MUST REJECT (accepted == 0, EG == 0) */
    CkrPageEvidenceInput p_neut;
    memset(&p_neut, 0, sizeof(p_neut));
    p_neut.page_id = 10;
    p_neut.p_entails[0] = 0.05f; p_neut.p_contradicts[0] = 0.05f; p_neut.p_neutral[0] = 0.90f;
    p_neut.p_entails[1] = 0.05f; p_neut.p_contradicts[1] = 0.05f; p_neut.p_neutral[1] = 0.90f;
    p_neut.post_action_probs[0] = 0.90f; p_neut.post_action_probs[1] = 0.10f;
    p_neut.post_action_probs[CKR_V41_MAX_ACTIONS + 0] = 0.10f; p_neut.post_action_probs[CKR_V41_MAX_ACTIONS + 1] = 0.90f;
    CkrPageScoreOut s_neut;
    ckr_score_candidate_page(split, 2U, 2U, &p_neut, 0.08f, 0.35f, 0.70f, 0.05f, &s_neut);

    /* (b) Polarizing page (keeps/worsens disagreement!) -> MUST REJECT (delta_d <= 0, accepted == 0) */
    CkrPageEvidenceInput p_pol = p_neut;
    p_pol.page_id = 11;
    p_pol.p_entails[0] = 0.50f; p_pol.p_contradicts[0] = 0.05f; p_pol.p_neutral[0] = 0.45f;
    p_pol.p_entails[1] = 0.50f; p_pol.p_contradicts[1] = 0.05f; p_pol.p_neutral[1] = 0.45f;
    p_pol.post_action_probs[0] = 0.99f; p_pol.post_action_probs[1] = 0.01f;
    p_pol.post_action_probs[CKR_V41_MAX_ACTIONS + 0] = 0.01f; p_pol.post_action_probs[CKR_V41_MAX_ACTIONS + 1] = 0.99f;
    CkrPageScoreOut s_pol;
    ckr_score_candidate_page(split, 2U, 2U, &p_pol, 0.08f, 0.35f, 0.70f, 0.05f, &s_pol);

    /* (c) All-world contradicting page -> MUST flag causes_conflict == 1 and REJECT */
    CkrPageEvidenceInput p_conf = p_neut;
    p_conf.page_id = 12;
    p_conf.p_entails[0] = 0.02f; p_conf.p_contradicts[0] = 0.90f; p_conf.p_neutral[0] = 0.08f;
    p_conf.p_entails[1] = 0.02f; p_conf.p_contradicts[1] = 0.90f; p_conf.p_neutral[1] = 0.08f;
    CkrPageScoreOut s_conf;
    ckr_score_candidate_page(split, 2U, 2U, &p_conf, 0.08f, 0.35f, 0.70f, 0.05f, &s_conf);

    /* (d) True calibration page (entails w0, contradicts w1 -> collapses world posterior & disagreement!) */
    CkrPageEvidenceInput p_cal = p_neut;
    p_cal.page_id = 13;
    p_cal.p_entails[0] = 0.92f; p_cal.p_contradicts[0] = 0.02f; p_cal.p_neutral[0] = 0.06f;
    p_cal.p_entails[1] = 0.02f; p_cal.p_contradicts[1] = 0.92f; p_cal.p_neutral[1] = 0.06f;
    p_cal.post_action_probs[0] = 0.96f; p_cal.post_action_probs[1] = 0.04f;
    p_cal.post_action_probs[CKR_V41_MAX_ACTIONS + 0] = 0.90f; p_cal.post_action_probs[CKR_V41_MAX_ACTIONS + 1] = 0.10f;
    CkrPageScoreOut s_cal;
    ckr_score_candidate_page(split, 2U, 2U, &p_cal, 0.08f, 0.35f, 0.70f, 0.05f, &s_cal);

    /* Test 4: Order invariance of obstruction_sig(w1, w2) == obstruction_sig(w2, w1) */
    int16_t ph1[CKR_V41_TORUS_DIM], ph2[CKR_V41_TORUS_DIM], sig12[CKR_V41_TORUS_DIM], sig21[CKR_V41_TORUS_DIM];
    for (uint32_t k = 0; k < CKR_V41_TORUS_DIM; k++) {
        ph1[k] = (int16_t)((int32_t)(k * 521U % 60000U) - 30000);
        ph2[k] = (int16_t)((int32_t)(k * 977U % 60000U) - 30000);
    }
    ckr_obstruction_sig_q15(ph1, ph2, sig12);
    ckr_obstruction_sig_q15(ph2, ph1, sig21);
    int sym_ok = (memcmp(sig12, sig21, sizeof(sig12)) == 0);

    int neg_ok = (s_neut.accepted == 0 && s_neut.eg_bits == 0.0f &&
                  s_pol.accepted == 0 && s_pol.delta_d_bits <= 0.0f &&
                  s_conf.accepted == 0 && s_conf.causes_conflict == 1 &&
                  s_cal.accepted == 1 && s_cal.eg_bits > 0.4f && s_cal.delta_d_bits > 0.1f);

    int ok = m1_blocked && shared_ok && neg_ok && sym_ok;
    if (json_out && json_cap > 0ULL) {
        snprintf(json_out, json_cap,
                 "{\"plugin\":\"ckr_sched_v41\",\"m1_guard_ok\":%s,\"shared_shortcut_ok\":%s,"
                 "\"neg_controls_ok\":%s,\"order_invariant_sig\":%s,"
                 "\"cal_eg_bits\":%.4f,\"cal_delta_d_bits\":%.4f,\"pol_delta_d_bits\":%.4f,\"passed\":%s}",
                 m1_blocked ? "true" : "false",
                 shared_ok ? "true" : "false",
                 neg_ok ? "true" : "false",
                 sym_ok ? "true" : "false",
                 s_cal.eg_bits, s_cal.delta_d_bits, s_pol.delta_d_bits,
                 ok ? "true" : "false");
    }
    return ok ? 0 : -1;
}

static const CatosPluginDescriptor CKR_SCHED_DESC = {
    CATOS_PLUGIN_ABI_VERSION,
    "ckr_sched_v41",
    "4.1.0",
    CATOS_PLUGIN_KIND_HOLO_CODEC,
    CATOS_CAP_CPU_X86_BASE,
    ckr_plugin_selftest,
    ckr_plugin_exec
};

const CatosPluginDescriptor *catos_plugin_describe(void) {
    return &CKR_SCHED_DESC;
}
