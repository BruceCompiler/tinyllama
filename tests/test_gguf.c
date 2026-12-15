#include <assert.h>
#include <stdio.h>

#include "common.h"
#include "gguf.h"

void test_gguf()
{
    printf("\n[Test GGUF]\n");

    // Test 1. Open the file 
    GGUFFile gf;
    const char* path = "models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf";
    printf("Opening file: %s\n\n", path);
    int ret = gguf_open(path, &gf);
    if (ret != 0) 
    {
        printf("Fail: Cannot open %s\n", path);
        return;
    }

    // Test 2. Validate header 
    assert(gf.hdr.magic == GGUF_MAGIC);
    assert(gf.hdr.version == 3);
    assert(gf.hdr.n_metadata > 0);
    assert(gf.hdr.n_tensor > 0);

    // Test 3. Parse metadata 
    printf("---- Parsing metadata----\n");
    ret = gguf_print_metadata(&gf);
    if (ret != 0)
    {
        fprintf(stderr, "FAILED: Metadata parsing error\n");
        gguf_close(&gf);
        return;
    }

    // Test 4. Parse tensor info 
    printf("---- Parsing tensor info----\n");
    gguf_parse_tensors(&gf);
    for(u64 i = 0; i < gf.hdr.n_tensor; i++)
    {
        GGUFTensorInfo* ti = &gf.tensor[i];
        printf("[%llu] %s shape: [", (unsigned long long)i, ti->name);
        for(u32 d = 0; d < ti->n_dims; d++)
        {
            printf("%llu", (unsigned long long)ti->dims[d]);
            if(d < ti->n_dims - 1) printf(",");
        }
        printf("] type %u\n", ti->type);
    }
    printf("---- Test and Find tensor ----\n");

    GGUFTensorInfo* ti = gguf_find_tensor(&gf, "token_embd.weight");
    if(ti)
    {
        printf("Found: %s\n", ti->name);
        printf("Shape: [%llu, %llu]\n", (unsigned long long)ti->dims[0], (unsigned long long)ti->dims[1]);
        printf("Type: %u\n", ti->type);

        void* data = gguf_get_tensor_data(&gf, ti);
        printf("Data pointer: %p\n", data);

        // Print some bytes 
        u8* bytes = (u8*)data;
        printf("First 16 bytes: ");
        for(int i = 0; i < 16; i++)
            printf("%02x", bytes[i]);
        printf("\n");
    }
    else 
    {
        printf("FAILED: tensor not found\n");
    }


    gguf_close(&gf);
    printf("PASS: GGUF File closed\n");
}

int main()
{
    test_gguf();
    return 0;
}
