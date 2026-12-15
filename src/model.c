#include "model.h"
#include "gguf.h"
#include "tensor.h"
#include "quant_k.h"
#include <math.h>
#include <string.h>
#include <stdio.h>
#include <stdlib.h>

static Tensor* tensor_from_gguf(GGUFFile* gf, GGUFTensorInfo* ti)
{
    if(!ti) return NULL;

    Tensor* t = malloc(sizeof(Tensor));
    if(!t) return NULL;

    t->ndim = ti->n_dims;
    t->size = 1;
    for(u32 i = 0; i < ti->n_dims; i++)
    {
        t->dims[i] = ti->dims[i];
        t->size *= ti->dims[i];
    }
    t->data = (f32*)malloc(t->size * sizeof(f32));
    if(!t->data)
    {
        free(t);
        return NULL;
    }

    void* raw = gguf_get_tensor_data(gf, ti);
    switch (ti->type) {
    case 0:
        // GGML_TYPE_F32
        memcpy(t->data, raw, t->size * sizeof(f32));
        break;
    case 12:
        // GGML_TYPE_Q4_K
        dequant_q4_k(t->data, raw, t->size);
        break;
    case 14:
        dequant_q6_k(t->data, raw, t->size);
        break;
    default:
        fprintf(stderr, "Unsupported tensor type");
        free(t->data);
        free(t);
        return NULL;
    }

    return t;
}


#define GET_META(gf, key, field) do { \
    GGUFMetaKV* kv = gguf_find_meta(gf, key); \
    if(!kv) { \
        fprintf(stderr, "Missing: %s\n", key); \
        return -1; \
    } \
    memcpy(&(field), &kv->value, sizeof(field)); \
} while(0)


#define GET_TENSOR(gf, name, field) do { \
    GGUFTensorInfo* ti = gguf_find_tensor(gf, name); \
    if(!ti) {\
        fprintf(stderr, "Missing: %s\n", name); \
        return -1; \
    } \
    field = tensor_from_gguf(gf, ti); \
    if(!field) { \
        fprintf(stderr, "Failed to convert: %s\n", name); \
        return -1; \
    } \
} while(0)


int llama_model_init(LLaMAModel *model, GGUFFile* gf)
{
    memset(model, 0, sizeof(LLaMAModel));
    LLaMAConfig* cfg = &model->cfg;

    // Step 1. Load the configuration
    GET_META(gf, "llama.embedding_length" , cfg->n_embd);   
    GET_META(gf, "llama.attention.head_count", cfg->n_heads);
    GET_META(gf, "llama.attention.head_count_kv", cfg->n_kv_heads);
    GET_META(gf, "llama.block_count", cfg->n_layers);
    GET_META(gf, "llama.feed_forward_length", cfg->n_ff);
    GET_META(gf, "llama.context_length", cfg->max_seq_len);
    GET_META(gf, "llama.rope.freq_base", cfg->rope_theta);
    GET_META(gf, "llama.attention.layer_norm_rms_epsilon", cfg->rms_eps);

    GGUFMetaKV* tokens_kv = gguf_find_meta(gf, "tokenizer.ggml.tokens");
    if(!tokens_kv || tokens_kv->type != GGUF_TYPE_ARRAY)
    {
        fprintf(stderr, "Missing or invalid: tokenizer.ggml.tokens");
        return -1;
    }
    cfg->vocab_size = (u32)tokens_kv->value.arr.len;

    // Step 2. Load the global tensors
    GET_TENSOR(gf, "token_embd.weight", model->embedding);
    GET_TENSOR(gf, "output_norm.weight", model->final_norm);
    GET_TENSOR(gf, "output.weight", model->lm_head); 

    // Step 3. Allocate layers array 
    model->layers = calloc(cfg->n_layers, sizeof(DecoderLayer));
    if(!model->layers)
    {
        fprintf(stderr, "Failed to allocate layers\n");
        return -1;
    }

    // Step 4. Load every tensors 
    char name[128];
    for(u32 i = 0; i < cfg->n_layers; i++)
    {
        DecoderLayer* layer = &model->layers[i];

        snprintf(name, sizeof(name), "blk.%u.attn_norm.weight", i);
        GET_TENSOR(gf, name, layer->attn_norm);

        snprintf(name, sizeof(name), "blk.%u.attn_q.weight", i);
        GET_TENSOR(gf, name, layer->q_proj);

        snprintf(name, sizeof(name), "blk.%u.attn_k.weight", i);
        GET_TENSOR(gf, name, layer->k_proj);

        snprintf(name, sizeof(name), "blk.%u.attn_v.weight", i);
        GET_TENSOR(gf, name, layer->v_proj);

        snprintf(name, sizeof(name), "blk.%u.attn_output.weight", i);
        GET_TENSOR(gf, name, layer->o_proj);

        snprintf(name, sizeof(name), "blk.%u.ffn_norm.weight", i);
        GET_TENSOR(gf, name, layer->ffn_norm);

        snprintf(name, sizeof(name), "blk.%u.ffn_gate.weight", i);
        GET_TENSOR(gf, name, layer->gate_proj);

        snprintf(name, sizeof(name), "blk.%u.ffn_up.weight", i);
        GET_TENSOR(gf, name, layer->up_proj);

        snprintf(name, sizeof(name), "blk.%u.ffn_down.weight", i);
        GET_TENSOR(gf, name, layer->down_proj);
    }
    return 0;
}

void llama_model_free(LLaMAModel *model)
{
    if(!model) return;

    tensor_free(model->embedding);
    tensor_free(model->final_norm);
    tensor_free(model->lm_head);

    if(model->layers)
    {
        for(u32 i = 0; i < model->cfg.n_layers; i++)
        {
            DecoderLayer* layer = &model->layers[i];
            tensor_free(layer->attn_norm);
            tensor_free(layer->q_proj);
            tensor_free(layer->k_proj);
            tensor_free(layer->v_proj);
            tensor_free(layer->o_proj);
            tensor_free(layer->ffn_norm);
            tensor_free(layer->gate_proj);
            tensor_free(layer->up_proj);
            tensor_free(layer->down_proj);
        }
        free(model->layers);
    }
}

void rms_norm(f32 *out, const f32 *x, const f32 *w, u32 dim, f32 eps)
{
    // Step 1. Calculate sum of squared elements across full vector 
    f32 sum_sq = 0.0f;
    for(u32 i = 0; i < dim; i++)
        sum_sq += x[i] * x[i];

    // Step 2. Compute RMS with epsilon 
    f32 inv_rms = 1.0f / sqrtf(sum_sq / (f32)dim + eps);

    // Step 3. Normalize input and apply learned scaling weight 
    for(u32 i = 0; i < dim; i++)
        out[i] = x[i] * inv_rms * w[i];
}

void swiglu(f32 *out, const f32 *gate, const f32 *up, u32 dim)
{
    for(u32 i = 0; i < dim; i++)
    {
        // SiLU = x * sigmoid(x) = x / ( 1 + e^-x)
        f32 silu = gate[i] / (1.0f + expf(-gate[i]));
        out[i] = silu * up[i];
    }
}

void rope(f32 *q, f32 *k, u32 pos, u32 n_heads, u32 n_kv_heads, u32 head_dim, f32 freq_base)
{
    u32 half = head_dim / 2;

    for(u32 i = 0; i < half; i++)
    {
        f32 freq  = powf(freq_base, -(f32)(2 * i) / (f32)head_dim);
        f32 angle = (f32)pos * freq;
        f32 c     = cosf(angle);
        f32 s     = sinf(angle);

        // Reuse c and s across all Q heads 
        for (u32 h = 0; h < n_heads; h++)
        {
            f32* v = q + h * head_dim;
            f32 x0 = v[2 * i];
            f32 x1 = v[2 * i + 1];
            v[2 * i]     = x0 * c - x1 * s;
            v[2 * i + 1] = x0 * s + x1 * c;
        }

        // Reuse c and s across all K heads 
        for (u32 h = 0; h < n_kv_heads; h++)
        {
            f32* v = k + h * head_dim;
            f32 x0 = v[2 * i];
            f32 x1 = v[2 * i + 1];
            v[2 * i]     = x0 * c - x1 * s;
            v[2 * i + 1] = x0 * s + x1 * c;
        }
    }
}

void causal_mha(Tensor *q, Tensor *k, Tensor *v, KVCache *cache, Tensor *out, u32 pos, const LLaMAConfig *cfg)
{
    // shape sanity
    if(cfg->n_kv_heads == 0 || cfg->n_heads % cfg->n_kv_heads != 0 || cfg->n_embd % cfg->n_heads != 0)
    {
        fprintf(stderr, "causal_mha: invalid head config\n");
        return;
    }

    const u32 head_dim = cfg->n_embd / cfg->n_heads;        // 2048 / 32 = 64
    const u32 kv_dim   = cfg->n_kv_heads * head_dim;        // 4 * 64 = 256
    const u32 group    = cfg->n_heads / cfg->n_kv_heads;    // 32 / 4 = 8
    const f32 scale    = 1.0f / sqrtf((f32)head_dim);       // 1 / sqrt(dk)

    if(pos >= cache->max_seq || cache->dim != kv_dim)
    {
        fprintf(stderr, "causal_mha: bad cache (dim=%u kv_dim=%u pos=%u)\n",
                cache->dim, kv_dim, pos);
        return;
    }

    // Step 1. Append current token's k/v 
    memcpy(cache->key + (size_t)pos * kv_dim, k->data, kv_dim * sizeof(f32));
    memcpy(cache->val + (size_t)pos * kv_dim, v->data, kv_dim * sizeof(f32));
    if(cache->cur_seq <= pos)
        cache->cur_seq = pos + 1;

    // Step 2. Scratch buffer for scores over positions 0..pos 
    f32* scores = (f32*)malloc((size_t)(pos + 1) * sizeof(f32));
    if(!scores)
    {
        fprintf(stderr, "causal_mha: out of memory\n");
        return;
    }

    // Step 3. calculate Q vectors 
    for(u32 i = 0; i < cfg->n_heads; i ++)
    {   
        const f32* qh = q->data + (size_t)i * head_dim;

        const u32 kh = i / group;       
        const f32* k_head = cache->key + (size_t)kh * head_dim;
        const f32* v_head = cache->val + (size_t)kh * head_dim;

        // 3a. calculate Q and historical K 
        for(u32 t = 0; t <= pos; t++)
        {
            const f32* kt = k_head + (size_t)t * kv_dim;
            f32 dot = 0.0f;
            for(u32 d = 0; d < head_dim; d++)
                dot += qh[d] * kt[d];
            scores[t] = dot * scale;
        }

        // 3b. softmax 
        softmax(scores, pos + 1);

        // 3c. 
        f32* oh = out->data + (size_t)i * head_dim;
        for(u32 d = 0; d < head_dim; d++)
            oh[d] = 0.0f;
        for(u32 t = 0; t <= pos; t++)
        {
            const f32 w = scores[t];
            const f32* vt = v_head + (size_t)t * kv_dim;
            for(u32 d = 0; d < head_dim; d++)
                oh[d] += w * vt[d];
        }
    }
    free(scores);

}

