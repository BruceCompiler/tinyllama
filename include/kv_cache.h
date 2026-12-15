#pragma once

#include "common.h"


/**
 * @brief KVCache structure for LLM autoregressive inference acceleration
 *
 * Stores all historical key and value vectors to avoid recompution
 */
typedef struct 
{
    f32* key;           ///< Continuous buffer to store all historical key vectors 
    f32* val;           ///< Continuous buffer to store all historical val vectors 
    u32 dim;            ///< Number of elements per K or V vector 
    u32 max_seq;        ///< Maximum number of tokens this cache can hold 
    u32 cur_seq;        ///< Current number of cached tokens 
} KVCache;


/**
 * @brief Initialize KV Cache
 *
 * @param[out] cache     Pointer to empty KVCache struct to initialize   
 * @param[in] dim        Number of elements in each key or value vector 
 * @param[in] max_seq    Maximum number of tokens the cache can hold.
 *
 * @note  The caller provides storage for the KVCache structure itself.
 *          This function allocates the key and value buffers.
 */
int kv_cache_init(KVCache* cache, u32 dim, u32 max_seq);

/**
 * @brief Reset the KV Cache for a new sequence.
 *
 * @param[in, out] cache Pointer to the initialized KV Cache to reset 
 *
 * @note  Sets the cached token count to zero without clearing or freeing
 *          the key and value buffers.
 */
void kv_cache_reset(KVCache* cache);

void kv_cache_free(KVCache* cache);

