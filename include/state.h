#pragma once 

#include "common.h"
#include "kv_cache.h"
#include "model.h"

/**
 * @brief Pre-allocated runtime scratch buffers for a single-token forward pass.
 *
 * All buffers are reused across layers and tokens to avoid per-step heap 
 * allocations during inference.
 */
typedef struct
{
    f32* x;         ///< Current hidden state along the residual stream [n_embd]
    f32* xb;        ///< Normalized activation buffer after RMSNorm [n_embd]
    f32* xb2;       ///< Branch output buffer (attn out_proj of ffn dwon_proj) [n_embd]
    f32* q;         ///< Query Projection buffer [n_heads * head_dim]
    f32* k;         ///< Key Projection buffer [n_kv_heads * head_dim]
    f32* v;         ///< Value Projection buffer [n_kv_heads * head_dim]
    f32* attn;      ///< Causal multi-head attention output buffer [n_heads * head_dim]
    f32* hb;        ///< FFN hidden buffer / SwiGLU output [n_ff]
    f32* hb2;       ///< FFN up-projection branch buffer [n_ff]
    f32* logits;    ///< Output vocabulary logits [vocab_size]
} RunState;

/**
 * @brief Allocates all runtime activation buffers based on model configuration
 *
 * @param[out] s  RunState struct to initialize
 * @param[in] cfg Model configuration 
 * @return 0 on success, a non-zero on allocation failure
 *
 * @note Must be paired with run_state_free() to release all buffers 
 */
int run_state_init(RunState* s, const LLaMAConfig* cfg);


/**
 * @brief Release all buffers inside RunState and reset pointers to NULL 
 *
 * @param[in, out] s Runstate struct to clean up(safe if NULL)
 */
void run_state_free(RunState* s);

int llama_forward(const LLaMAModel* model, RunState* s, KVCache* cache, u32 token, u32 pos);

