#pragma once

#include "common.h"
#include "gguf.h"
#include "tensor.h"
#include "kv_cache.h"


/**
 * @brief TinyLlama 1.1B model config 
 */
typedef struct 
{
    u32 vocab_size;         ///< tokenizer.ggml.tokens 
    u32 n_embd;             ///< llama.embedding_length
    u32 n_heads;            ///< llama.attention.head_count 
    u32 n_kv_heads;         ///< llama.attention.head_count_kv 
    u32 n_layers;           ///< llama.block_count 
    u32 n_ff;               ///< llama.feed_forwad_length
    u32 max_seq_len;        ///< llama.context_length
    f32 rope_theta;         ///< llama.rope.freq_base
    f32 rms_eps;            ///< llama.attention.layer_norm_rms_epsilon
} LLaMAConfig;

/**
 * @brief Single decoder layer 
 */
typedef struct 
{
    // Attention block 
    Tensor* attn_norm;  ///< RMSNorm weight before multi-head attention  [dim] 
    Tensor* q_proj;     ///< Query projection [dim, dim]
    Tensor* k_proj;     ///< Key projection [dim, kv_dim]
    Tensor* v_proj;     ///< Value projection [dim, kv_dim]
    Tensor* o_proj;     ///< Output projection [dim, dim]

    // FFN blcok 
    Tensor* ffn_norm;   ///< RMSNorm weight before FFN(Feed Forward Network) [dim] 
    Tensor* gate_proj;  ///< SwiGLU gate branch linear weights [dim, hidden_dim]
    Tensor* up_proj;    ///< SwiGLU up branch linear weights [dim, hidden_dim]
    Tensor* down_proj;  ///< SwiGLU output reduction linear weights [hidden_dim, dim]
} DecoderLayer;

/**
 * @brief Full LLaMA model  
 */
typedef struct 
{
    LLaMAConfig cfg;        ///< model config  
    Tensor* embedding;      ///< Token embedding table [vocab_size, dim] 
    DecoderLayer* layers;   ///< Array of all decoder layers [n_layers]
    Tensor* final_norm;     ///< Final RMSNorm weight [dim]
    Tensor* lm_head;        ///< Output projection [dim, vocab_size] 
} LLaMAModel;


/**
 * @brief RMSNorm normalization core calculation 
 *
 * @param[out]  out         ///< Normalized output vector buffer [dim]
 * @param[in]   x           ///< Raw input feature vector [dim]
 * @param[in]   w           ///< Learnable RMSNorm scaling weights loaded from GGUF [dim] 
 * @param[in]   dim         ///< Hidden vector dimension size 
 * @param[in]   eps         ///< Epsilon for numerical stability 
 *
 * @note out = (x / RMS(x)) * w, where RMS(x) = sqrt(mean(x^2) + eps)
 */
void rms_norm(f32* out, const f32* x, const f32* w, u32 dim, f32 eps);


/**
 * @brief SwiGLU activation for LLaMA FFN(Feed Forward Network)
 *
 * @param[out] out     Ouput vector [dim]
 * @param[in]  gate    Gate projection output [dim]
 * @param[in]  up      Up projection output [dim]
 * @param[in]  dim     Vector dimension 
 *
 * @note out = SiLU(gate) * up, where SiLU(x) = x * sigmod(x)
 */
void swiglu(f32* out, const f32* gate, const f32* up, u32 dim);

/**
 * @brief Allocate all model memory based on configuration 
 *
 * @param[out] model   Model struct to initialize 
 * @param[in]  cfg     Model configuration 
 * @return 0 on success, non-zero on allocation failure  
 *
 * @note must call llama_model_free() to release memory 
 */
int llama_model_init(LLaMAModel* model, GGUFFile* gf);


/**
 * @brief Free all model memory 
 *
 * @param[in, out] model    Loaded model struct to destroy 
 *
 * @note safe to call with NULL, sets all pointers to NULL after free 
 */
void llama_model_free(LLaMAModel* model);

/**
 * @brief Apply Rotary Position Embedding to Q and K vectors 
 *
 * @param[in, out] q         Query vector (modified in-place)
 * @param[in, out] k         Key vector (modified in-place)
 * @param[in] pos            Token position index  
 * @param[in] n_heads 
 * @param[in] n_kv_heads 
 * @param[in] head_dim       Single head dimension (dim / n_heads)
 * @param[in] freq_base      RoPE base frequency
 */
void rope(f32* q, f32* k, u32 pos, u32 n_heads, u32 n_kv_heads, u32 head_dim, f32 freq_base);

/**
 * @brief Causal Multi-Head Attention with built-in KV Cache read/write logic 
 *
 * @param[in] q             Curerrent token query tensor  
 * @param[in] k             Current token key tensor 
 * @param[in] v             Current token value tensor 
 * @param[in, out] cache    Global pre-allocated KV Cache storage 
 * @param[out] out          Aggregated attention output tensor 
 * @param[in] pos           Current sequence position index of this token 
 * @param[in] cfg           Model config (for head counts)
 */
void causal_mha(Tensor* q, Tensor* k, Tensor* v, KVCache* cache, Tensor* out, u32 pos, const LLaMAConfig* cfg);


