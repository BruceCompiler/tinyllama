#include <stdlib.h>
#include <string.h>

#include "kv_cache.h"

int kv_cache_init(KVCache *cache, u32 dim, u32 max_seq)
{
    if(!cache || dim == 0 || max_seq == 0) return -1;

    memset(cache, 0, sizeof(*cache));
    cache->dim = dim;
    cache->max_seq = max_seq;
    cache->cur_seq = 0;

    size_t total_elems = (size_t)dim * (size_t)max_seq;

    // Allocate memory for all key vectors
    cache->key = (f32*)calloc(total_elems, sizeof(f32));
    // Allocate memory for all val vectors 
    cache->val = (f32*)calloc(total_elems, sizeof(f32));

    if(!cache->key || !cache->val)
    {
        kv_cache_free(cache);
        return -1;
    }
    return 0;
}

void kv_cache_reset(KVCache* cache)
{
    if(!cache) return;
    // Reset token counter to zero
    cache->cur_seq = 0;

    size_t bytes = (size_t)cache->dim * (size_t)cache->max_seq * sizeof(f32);

    // Fill key buffer with zero 
    memset(cache->key, 0, bytes);
    // Fill val buffer with zero
    memset(cache->val, 0, bytes);
}

void kv_cache_free(KVCache *cache)
{
    if(!cache) return;
    free(cache->key);
    free(cache->val);
    memset(cache, 0, sizeof(*cache));
}

