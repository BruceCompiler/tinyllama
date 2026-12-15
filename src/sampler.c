#include "sampler.h"
#include <stdlib.h>
#include <math.h>
#include <string.h>

static f32 random_32(u64* state)
{
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;

    u64 x = (*state) * 0x2545F4914F6CDD1DULL;
    return (f32)(x >> 40) / 16777216.0f;
}

static int compare_prob_desc(const void* a, const void* b)
{
    const ProbIndex* pa = (const void*)a;
    const ProbIndex* pb = (const void*)b;
    if(pa->prob > pb->prob) return -1;
    if(pa->prob < pb->prob) return 1;
    return 0;
}

static void softamx_inplace(f32* x, u32 size)
{
    f32 max_val = x[0];
    for(u32 i = 0; i < size; i++)
        if(x[i] > max_val) max_val = x[i];

    f32 sum = 0.0f;
    for(u32 i = 0; i < size; i++)
    {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }

    f32 inv_sum = 1.0f / sum;
    for(u32 i = 0; i < size; i++)
        x[i] *= inv_sum;
}

int sampler_init(Sampler* s, u32 vocab_size, f32 temperature, f32 top_p, u64 rng_seed)
{
    if(!s || vocab_size == 0) return -1;

    memset(s, 0, sizeof(*s));
    s->vocab_size = vocab_size;
    s->temperature = temperature;
    s->top_p = top_p;

    s->rng_state = (rng_seed != 0) ? rng_seed : 1337ULL;

    s->prob_index = (ProbIndex*)malloc((size_t)vocab_size * sizeof(ProbIndex));
    if(!s->prob_index) return -1;
    return 0;
}

void sampler_free(Sampler *s)
{
    if(!s) return;
    free(s->prob_index);
    memset(s, 0, sizeof(*s));
}

u32 sample_argmax(const f32 *logits, u32 vocab_size)
{
    u32 best_id = 0;
    f32 best_val = logits[0];

    for(u32 i = 1; i < vocab_size; i++)
    {
        if(logits[i] > best_val)
        {
            best_val = logits[i];
            best_id = i;
        }
    }
    return best_id;
}


u32 sampler_sample(Sampler *s, f32 *logits)
{
    if(s->temperature <= 0) return sample_argmax(logits, s->vocab_size);

    f32 inv_temp = 1.0f / s->temperature;
    for(u32 i = 0; i < s->vocab_size; i++)
        logits[i] *= inv_temp;

    softamx_inplace(logits, s->vocab_size);

    f32 coin = random_32(&s->rng_state);

    u32 n_cand = 0;
    const f32 cutoff = (1.0f - s->top_p) / (f32)(s->vocab_size - 1);
    for(u32 i = 0; i < s->vocab_size; i++)
    {
        if(logits[i] >= cutoff)
        {
            s->prob_index[n_cand].id = i;
            s->prob_index[n_cand].prob = logits[i];
            n_cand++;
        }
    }

    qsort(s->prob_index, n_cand, sizeof(ProbIndex), compare_prob_desc);

    f32 cumulative_prob = 0.0f;
    u32 last_idx = n_cand - 1;
    for(u32 i = 0; i < n_cand; i++)
    {
        cumulative_prob += s->prob_index[i].prob;
        if(cumulative_prob > s->top_p)
        {
            last_idx = i;
            break;
        }
    }

    f32 r = coin * cumulative_prob;

    f32 cdf = 0.0f;
    for(u32 i = 0; i <= last_idx; i++)
    {
        cdf += s->prob_index[i].prob;
        if(r < cdf)
            return s->prob_index[i].id;
    }

    return s->prob_index[last_idx].id;
}
