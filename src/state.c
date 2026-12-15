#include "state.h"
#include "gguf.h"
#include "model.h"
#include "tensor.h"
#include <string.h>
#include <stdlib.h>

int run_state_init(RunState *s, const LLaMAConfig *cfg)
{
    if(!s || !cfg)
    {
        return -1;
    }

    if (cfg->n_embd == 0 || cfg->n_heads == 0 || cfg->n_kv_heads == 0 ||
            cfg->n_ff == 0 || cfg->vocab_size == 0 || cfg->n_embd % cfg->n_heads != 0)
    {
        return -1;
    }

    memset(s, 0, sizeof(*s));

    const u32 dim = cfg->n_embd;
    const u32 head_dim = dim / cfg->n_heads;
    const u32 kv_dim = cfg->n_kv_heads * head_dim;
    const u32 q_dim = cfg->n_heads * head_dim;
    const u32 n_ff = cfg->n_ff;
    const u32 vocab_size = cfg->vocab_size;

    s->x = (f32*)calloc((size_t)dim, sizeof(f32));
    s->xb = (f32*)calloc((size_t)dim, sizeof(f32));
    s->xb2 = (f32*)calloc((size_t)dim, sizeof(f32));
    s->q = (f32*)calloc((size_t)q_dim, sizeof(f32));
    s->k = (f32*)calloc((size_t)kv_dim, sizeof(f32));
    s->v = (f32*)calloc((size_t)kv_dim, sizeof(f32));
    s->attn = (f32*)calloc((size_t)q_dim, sizeof(f32));
    s->hb = (f32*)calloc((size_t)n_ff, sizeof(f32));
    s->hb2 = (f32*)calloc((size_t)n_ff, sizeof(f32));
    s->logits = (f32*)calloc((size_t)vocab_size, sizeof(f32));

    if(!s->x || !s->xb || !s->xb2 || !s->q || !s->k ||
            !s->v || !s->attn || !s->hb || !s->hb2 || !s->logits)
    {
        run_state_free(s);
        return -1;
    }
    return 0;
}

void run_state_free(RunState *s)
{
    if(!s)  return;

    free(s->x);
    free(s->xb);
    free(s->xb2);
    free(s->q);
    free(s->k);
    free(s->v);
    free(s->attn);
    free(s->hb);
    free(s->hb2);
    free(s->logits);

    memset(s, 0, sizeof(*s));
}

int llama_forward(const LLaMAModel *model, RunState *s, KVCache *cache, u32 token, u32 pos)
{
    if(!model || !s || !cache)  return -1;

    const LLaMAConfig* cfg = &model->cfg;
    const u32 dim = cfg->n_embd;
    const u32 head_dim = dim / cfg->n_heads;
    const u32 kv_dim = cfg->n_kv_heads * head_dim;
    const u32 q_dim = cfg->n_heads * head_dim;
    const u32 n_ff = cfg->n_ff;

    if(token >= cfg->vocab_size || pos >= cfg->max_seq_len) return -1;

    // Step 1. Embedding copy current token into hidden 
    const f32* emb_row = model->embedding->data + (size_t)token * dim;
    memcpy(s->x, emb_row, (size_t)dim * sizeof(f32));

    // Step 2. 22 DecoderLayer
    for(u32 l = 0; l < cfg->n_layers; l++)
    {
        const DecoderLayer* layer = &model->layers[l];

        // Attn 
        rms_norm(s->xb, s->x, layer->attn_norm->data, dim, cfg->rms_eps);

        linear(s->q, s->xb, layer->q_proj->data, dim, q_dim);
        linear(s->k, s->xb, layer->k_proj->data, dim, kv_dim);
        linear(s->v, s->xb, layer->v_proj->data, dim, kv_dim);

        rope(s->q, s->k, pos, cfg->n_heads, cfg->n_kv_heads, head_dim, cfg->rope_theta);

        // temporary Tensor 
        Tensor q_t = {.dims = {cfg->n_heads, head_dim, 0, 0}, .ndim = 2, .size = q_dim, .data = s->q};
        Tensor k_t = {.dims = {cfg->n_kv_heads, head_dim, 0, 0}, .ndim = 2, .size = kv_dim, .data = s->k};
        Tensor v_t = {.dims = {cfg->n_kv_heads, head_dim, 0, 0}, .ndim = 2, .size = kv_dim, .data = s->v};
        Tensor out_t = {.dims = {cfg->n_heads, head_dim, 0, 0}, .ndim = 2, .size = q_dim, .data = s->attn};
        
        causal_mha(&q_t, &k_t, &v_t, &cache[l], &out_t, pos, cfg);

        linear(s->xb2, s->attn, layer->o_proj->data, q_dim, dim);
        vec_add(s->x, s->x, s->xb2, dim);

        // FFN 
        rms_norm(s->xb, s->x, layer->ffn_norm->data, dim, cfg->rms_eps);

        linear(s->hb, s->xb, layer->gate_proj->data, dim, n_ff);
        linear(s->hb2, s->xb, layer->up_proj->data, dim, n_ff);

        swiglu(s->hb, s->hb, s->hb2, n_ff);

        linear(s->xb2, s->hb, layer->down_proj->data, n_ff, dim);
        vec_add(s->x, s->x, s->xb2, dim);
    }

    rms_norm(s->x, s->x, model->final_norm->data, dim, cfg->rms_eps);
    linear(s->logits, s->x, model->lm_head->data, dim, cfg->vocab_size);
    return 0;
}
