#include <stdio.h>

#include "kv_cache.h"

void test_kv_cache()
{
    printf("\n[KV Cache Uint Test]\n");
    KVCache cache;

    kv_cache_init(&cache, 512, 2048);

    cache.cur_seq = 10;
    printf("Cached token count before reset: %u\n", cache.cur_seq);

    kv_cache_reset(&cache);
    printf("Cached token count after reset: %u\n", cache.cur_seq);
}


int main()
{
    test_kv_cache();
    return 0;
}
