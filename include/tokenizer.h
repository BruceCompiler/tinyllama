#pragma once

#include "gguf.h"

typedef struct 
{
    char** vocab;
    u32 vocab_size;
    f32* scores;
} Tokenizer;

typedef struct 
{
    char str[64];
    u32 len;
} BpeSym;

int tokenizer_init(Tokenizer* tok, GGUFFile* gf);
void tokenizer_free(Tokenizer* tok);
const char* tokenizer_decode(const Tokenizer* tok, u32 token_id);
u32 tokenizer_encode(const Tokenizer* tok, const char* text, bool bos, bool eos, u32* out_ids, u32 max_ids);
