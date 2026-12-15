#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#include "gguf.h"
#include "kv_cache.h"
#include "sampler.h"
#include "tokenizer.h"
#include "state.h"
#include "model.h"


int main(int argc, char** argv)
{
    const char* model_path = (argc > 1) ? argv[1] : "./models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf";

    GGUFFile gf;
    LLaMAModel model;
    Tokenizer tok;
    RunState state;
    Sampler sampler;

    printf("Loading model: %s\n", model_path);
    if(gguf_open(model_path, &gf) != 0) return 1;
    if(llama_model_init(&model, &gf) != 0) return 1;
    if(tokenizer_init(&tok, &gf) != 0) return 1;
    if(run_state_init(&state, &model.cfg) != 0) return 1;
    if(sampler_init(&sampler, model.cfg.vocab_size, 0.0f, 0.9f, 43) != 0) return 1;

    const u32 n_layers = model.cfg.n_layers;
    const u32 head_dim = model.cfg.n_embd / model.cfg.n_heads;
    const u32 kv_dim = model.cfg.n_kv_heads * head_dim;

    KVCache* cache = (KVCache*)calloc(n_layers, sizeof(KVCache));
    if(!cache) return 1;
    for(u32 i = 0; i < n_layers; i++)
        kv_cache_init(&cache[i], kv_dim, model.cfg.max_seq_len);
    printf("Chat ready ! (Input /reset to clean memory, Input exit or quit to leave)\n");

    u32 pos = 0;
    char input[512];
    char prompt_text[512 + 128];
    u32 prompt_token[1024];

    while(1)
    {
        printf("[You]: ");
        fflush(stdout);

        if(!fgets(input, sizeof(input), stdin)) break;

        size_t len = strlen(input);
        while(len > 0 && (input[len - 1] == '\n' || input[len - 1] == '\r'))
            input[--len] = '\0';

        if(len == 0) continue;

        if(strcmp(input, "exit") == 0 || strcmp(input, "quit") == 0) break;
        if(strcmp(input, "/reset") == 0)
        {
            for(u32 i = 0; i < n_layers; i++) kv_cache_reset(&cache[i]);
            pos = 0;
            printf("clear context");
            continue;
        }

        if(pos + 300 >= model.cfg.max_seq_len)
        {
            for(u32 i = 0; i < n_layers; i++) kv_cache_reset(&cache[i]);
            pos = 0;
            printf("context has been maximum, auto start a new chat\n");
        }
        u32 n_prompt = 0;
        if(pos == 0)
        {
            n_prompt += tokenizer_encode(&tok, "[AI]: \nYou are a helpful assistant.",
                    true, true, prompt_token + n_prompt, 1024 - n_prompt);
        }
        else 
        {
            prompt_token[n_prompt++] = 2;       
        }

        snprintf(prompt_text, sizeof(prompt_text), "\n<|user|>\n%s", input);
        n_prompt += tokenizer_encode(&tok, prompt_text, false, true, prompt_token + n_prompt, 1024 - n_prompt);
        n_prompt += tokenizer_encode(&tok, "\n<|assistant|>\n", false, false, prompt_token + n_prompt, 1024 - n_prompt);

        for(u32 i = 0; i < n_prompt; i++)
        {
            if(llama_forward(&model, &state, cache, prompt_token[i], pos) != 0)
            {
                fprintf(stderr, "\nForward failed at pos %u\n", pos);
                goto cleanup;
            }
            pos++;
        }

        printf("Assistant: ");
        fflush(stdout);

        for(u32 step = 0; step < 256 && pos < model.cfg.max_seq_len; step++)
        {
            u32 next_token = sampler_sample(&sampler, state.logits);
            if(next_token == 2) break;

            printf("%s", tokenizer_decode(&tok, next_token));
            fflush(stdout);

            if(llama_forward(&model, &state, cache, next_token, pos) != 0)
            {
                fprintf(stderr, "\nForward failed at pos %u\n", pos);
                break;
            }
            pos++;
        }
        printf("\n\n");

    }

cleanup:
    for(u32 i = 0; i < n_layers; i++)
        kv_cache_free(&cache[i]);
    free(cache);
    sampler_free(&sampler);
    run_state_free(&state);
    tokenizer_free(&tok);
    llama_model_free(&model);
    gguf_close(&gf);

    return 0;
}
