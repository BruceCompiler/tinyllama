#pragma once

#include "common.h"

typedef struct 
{
    f32 prob;
    u32 id;
} ProbIndex;

typedef struct 
{
    u32 vocab_size;
    f32 temperature;
    f32 top_p;
    u64 rng_state;
    ProbIndex* prob_index;
} Sampler;

int sampler_init(Sampler* s, u32 vocab_size, f32 temperature, f32 top_p, u64 rng_seed);
void sampler_free(Sampler* s);

u32 sample_argmax(const f32* logits, u32 vocab_size);
u32 sampler_sample(Sampler* s, f32* logits);
