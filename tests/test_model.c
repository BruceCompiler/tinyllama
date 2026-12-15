#include "common.h"
#include "kv_cache.h"
#include "model.h"
#include "gguf.h"
#include "tensor.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

void test_model_init()
{
    GGUFFile gf;
    const char* path = "models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf";
    int ret = gguf_open(path, &gf);
    if(ret != 0)
    {
        printf("[FAIL] Cannot open: %s\n", path);
        return;
    }

    LLaMAModel model;
    if(llama_model_init(&model, &gf) != 0)
    {
        printf("[FAIL] llama_mdoel_init\n");
        return;
    }

    printf("    n_embd: %u\n", model.cfg.n_embd);
    printf("    n_heads: %u\n", model.cfg.n_heads);
    printf("    n_layers: %u\n", model.cfg.n_layers);
    printf("    vocab_size: %u\n", model.cfg.vocab_size);

    llama_model_free(&model);
    printf("[PASS] llama_mdoel_init\n");
}

static int g_failure = 0;

static void check_vec_near(const char* name, const f32* got, const f32* want, u32 n, f32 tol)
{
    int fails = 0;

    printf("  %s (tol = %g)\n", name, tol);
    printf("    %-4s %12s %12s %12s  %s\n", "idx", "got", "want", "diff", "result");

    for(u32 i = 0; i < n; i++)
    {
        f32 diff = fabsf(got[i] - want[i]);
        int bad = diff > tol;

        printf("    [%u]  %12.6f  %12.6f  %12.6e  %s\n", i, got[i], want[i], diff, bad ? "FAIL": "PASS");
        if(bad) fails++;
    }
    printf("    -> %s\n", fails ? "FAIL" : "PASS");
    g_failure += fails;
}

/* rms_norm: mean(x^2)=7.5 -> out = x / sqrt(7.5) */
static void test_rms_norm_basic()
{
    printf("\n[Test RMSNorm basic]\n");
    const f32 x[] = {1.0f, 2.0f, 3.0f, 4.0f};
    const f32 w[] = {1.0f, 1.0f, 1.0f, 1.0f};
    const f32 want[] = {0.365148f, 0.730297f, 1.095445f, 1.460593f};
    f32 out[4];

    rms_norm(out, x, w, 4, 0.0f);
    check_vec_near("rms_norm(x=[1,2,3,4], w=1, eps=0)", out, want, 4, 1e-5f);
}

static void test_swiglu_basic()
{
    printf("\n[Test SwiGLU basic]\n");
    const f32 gate[] = {1.0f, -1.0f, 0.0f};
    const f32 up[] = {1.0f, 1.0f, 1.0f};
    const f32 want[] = {0.731059f, -0.268941f, 0.0f};
    f32 out[4];

    swiglu(out, gate, up, 3);
    check_vec_near("SwiGLU(gate=[1, -1, 0], up=1)",out, want, 3, 1e-5f);
}

static void test_rope_basic()
{
    printf("\n[Test RoPE basic]\n");
    f32 q[] = {1.0f, 0.0f, 0.0f, 0.0f};
    f32 k[] = {0.0f, 0.0f, 0.0f, 0.0f};
    const f32 want[] = {0.540302f, 0.0f, 0.841471f, 0.0f};

    rope(q, k, 1, 1, 1, 4, 10000.0f);
    check_vec_near("RoPE(pox=1, q=[1,0,0,0])", q, want, 4, 1e-5f);

}


static void test_causal_mha(void)
{
    printf("\n[Test Causal mha]\n");

    LLaMAConfig cfg;
    cfg.vocab_size = 32000;
    cfg.n_embd = 2048;
    cfg.n_heads = 32;           // Number of Query 
    cfg.n_kv_heads = 4;         // Number of K/V (GQA=32/4=8)
    cfg.n_layers = 22;
    cfg.n_ff = 5632;
    cfg.max_seq_len = 2048;
    cfg.rope_theta = 10000.0f;
    cfg.rms_eps = 1e-5;

    u32 head_dim = cfg.n_embd / cfg.n_heads;    // 64
    u32 kv_dim = cfg.n_kv_heads * head_dim;
    u32 test_pos = 5;
    
    // Initialize KV Cache 
    KVCache cache;
    cache.max_seq = 128;
    cache.dim = kv_dim;
    cache.cur_seq = 0;
    cache.key = (f32*)calloc((size_t)cache.max_seq * kv_dim, sizeof(f32));
    cache.val = (f32*)calloc((size_t)cache.max_seq * kv_dim, sizeof(f32));

    if (!cache.key || !cache.val)
    {
        fprintf(stderr, "KV Cache allocate memory failed\n");
        return;
    }

    // Initialize tensor (Q, K, V)
    Tensor q, k, v, out;
        
    q.ndim = 1;
    q.dims[0] = cfg.n_embd;
    q.size = cfg.n_embd;
    q.data = (f32*)malloc(cfg.n_embd * sizeof(f32));

    k.ndim = 1;
    k.dims[0] = kv_dim;
    k.size = kv_dim;
    k.data = (f32*)malloc(kv_dim * sizeof(f32));

    v.ndim = 1;
    v.dims[0] = kv_dim;
    v.size = kv_dim;
    v.data = (f32*)malloc(kv_dim * sizeof(f32));

    out.ndim = 1;
    out.dims[0] = cfg.n_embd;
    out.size = cfg.n_embd;
    out.data = (f32*)malloc(cfg.n_embd * sizeof(f32));

    // Padding the mock data 
    for(u32 i = 0; i < cfg.n_embd; i++) q.data[i] = (f32)(i%100) * 0.001f;
    for(u32 i = 0; i < kv_dim; i++) k.data[i] = (f32)((i+13)%100) * 0.001f;
    for(u32 i = 0; i < kv_dim; i++) v.data[i] = (f32)((i+37)%100) * 0.01f;

    for(u32 p = 0; p < test_pos; p++)
    {
        for(u32 i = 0; i < kv_dim; i++)
        {
            k.data[i] += 0.0001f * p;
            v.data[i] += 0.0001f * p;
        }
        causal_mha(&q, &k, &v, &cache, &out, p, &cfg);
    }

    printf("->Calculate target pos = %u causal_mha \n", test_pos);
    causal_mha(&q, &k, &v, &cache, &out, test_pos, &cfg);

    for(int i = 0; i < 4; i++)
    {
        printf("out[%d]=%.6f\n", i, out.data[i]);
    }

    printf("After updating, cache.cur_seq = %u(Expect = %u)\n", cache.cur_seq, test_pos + 1);

    free(cache.key);
    free(cache.val);
    free(q.data);
    free(k.data);
    free(v.data);
    free(out.data);
}

int main()
{
    test_model_init();
    test_rms_norm_basic();
    test_swiglu_basic();
    test_rope_basic();
    test_causal_mha();
    return 0;
}
