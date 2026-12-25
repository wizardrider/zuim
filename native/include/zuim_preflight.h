#ifndef ZUIM_PREFLIGHT_H
#define ZUIM_PREFLIGHT_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

/* Experimental ABI, model-free. No inference or memory measurement. */
#define ZUIM_PREFLIGHT_ABI_VERSION UINT32_C(1)
#define ZUIM_PROFILE_ECO UINT32_C(1)
#define ZUIM_PROFILE_STANDARD UINT32_C(2)
#define ZUIM_PROFILE_COMPATIBILITY UINT32_C(3)
#define ZUIM_PREFLIGHT_OK UINT32_C(0)
#define ZUIM_PREFLIGHT_INVALID UINT32_C(1)
#define ZUIM_PREFLIGHT_BUDGET_EXCEEDED UINT32_C(2)
#define ZUIM_PREFLIGHT_UNAVAILABLE UINT32_C(3)

uint32_t zuim_preflight_abi_version(void);
/* A successful request check is NOT model availability or qualification.
 * Input/output counts must be computed with the exact tokenizer by the host.
 * Single slot only. No allocations or side effects. */
uint32_t zuim_preflight_request(uint32_t profile, uint32_t input_tokens,
                                uint32_t output_tokens, uint32_t batch);
/* Returns the design budget, not measured memory. Zero for unknown profile. */
uint64_t zuim_preflight_budget_bytes(uint32_t profile);
/* No backend is linked in this prototype; always UNAVAILABLE. */
uint32_t zuim_preflight_model_status(void);

#ifdef __cplusplus
}
#endif
#endif
