#include "zuim_preflight.h"

static uint32_t max_context(uint32_t profile) {
    switch (profile) {
    case ZUIM_PROFILE_ECO: return 512;
    case ZUIM_PROFILE_STANDARD: return 2048;
    case ZUIM_PROFILE_COMPATIBILITY: return 4096;
    default: return 0;
    }
}
uint32_t zuim_preflight_abi_version(void) { return ZUIM_PREFLIGHT_ABI_VERSION; }
uint64_t zuim_preflight_budget_bytes(uint32_t profile) {
    const uint64_t mib = UINT64_C(1048576);
    switch (profile) {
    case ZUIM_PROFILE_ECO: return 768 * mib;
    case ZUIM_PROFILE_STANDARD: return 1024 * mib;
    case ZUIM_PROFILE_COMPATIBILITY: return 2048 * mib;
    default: return 0;
    }
}
uint32_t zuim_preflight_request(uint32_t profile, uint32_t input_tokens,
                                uint32_t output_tokens, uint32_t batch) {
    uint32_t limit = max_context(profile);
    if (!limit || !input_tokens || !batch) return ZUIM_PREFLIGHT_INVALID;
    /* Subtraction after bounds check prevents unsigned wraparound. */
    if (batch != 1 || input_tokens > limit || output_tokens > limit - input_tokens)
        return ZUIM_PREFLIGHT_BUDGET_EXCEEDED;
    return ZUIM_PREFLIGHT_OK;
}
uint32_t zuim_preflight_model_status(void) { return ZUIM_PREFLIGHT_UNAVAILABLE; }
