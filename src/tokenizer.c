#include "tokenizer.h"
#include "gguf.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int lookup_vocab(const Tokenizer* tok, const char* s)
{
    for(u32 i = 0; i < tok->vocab_size; i++)
        if (strcmp(tok->vocab[i], s) == 0) return (int)i;
    return -1;
}

static u32 utf8_char_len(u8 c)
{
    if((c & 0x80) == 0)     return 1;
    if((c & 0xE0) == 0xC0)  return 2;
    if((c & 0xF0) == 0xE0)  return 3;
    if((c & 0xF8) == 0xF0)  return 4;
    return 1;
}

int tokenizer_init(Tokenizer *tok, GGUFFile *gf)
{
    memset(tok, 0, sizeof(*tok));

    GGUFMetaKV* kv = gguf_find_meta(gf, "tokenizer.ggml.tokens");
    if(!kv || kv->type != GGUF_TYPE_ARRAY)
    {
        fprintf(stderr, "Tokenizer Error: missing tokenizer.ggml.tokens");
        return -1;
    }

    tok->vocab_size = (u32)kv->value.arr.len;
    tok->vocab = (char**)calloc(tok->vocab_size, sizeof(char*));

    if(!tok->vocab) return -1;

    u8* ptr = (u8*)kv->value.arr.data;
    for(u32 i = 0; i < tok->vocab_size; i++)
    {
        u64 len = *(u64*)ptr;
        ptr += 8;

        tok->vocab[i] = (char*)malloc((size_t)len + 1);
        if(!tok->vocab[i])
        {
            tokenizer_free(tok);
            return -1;
        }
        memcpy(tok->vocab[i], ptr, (size_t)len);
        tok->vocab[i][len] = '\0';
        ptr += len;
    }


    // Load BPE 
    GGUFMetaKV* scores_kv = gguf_find_meta(gf, "tokenizer.ggml.scores");
    if(scores_kv && scores_kv->type == GGUF_TYPE_ARRAY && 
            scores_kv->value.arr.len == tok->vocab_size)
    {
        tok->scores = (f32*)malloc((size_t)tok->vocab_size * sizeof(f32));
        if(!tok->scores)
        {
            tokenizer_free(tok);
            return -1;
        }
        memcpy(tok->scores, scores_kv->value.arr.data, (size_t)tok->vocab_size * sizeof(f32));
    }
    return 0;
}

void tokenizer_free(Tokenizer *tok)
{
    if(!tok) return;
    if(tok->vocab)
    {
        for(u32 i = 0; i < tok->vocab_size; i++)
            free(tok->vocab[i]);
        free(tok->vocab);
    }
    free(tok->scores);
    memset(tok, 0, sizeof(*tok));
}

const char* tokenizer_decode(const Tokenizer* tok, u32 token_id)
{
    static char buf[512];

    if(!tok || token_id >= tok->vocab_size) return "";

    const char* raw = tok->vocab[token_id];

    unsigned int byte_val = 0;
    if(sscanf(raw, "<0x%02X>", &byte_val) == 1 && strlen(raw) == 6)
    {
        buf[0] = (char)byte_val;
        buf[1] = '\0';
        return buf;
    }

    size_t out_idx = 0;
    for(size_t i = 0; raw[i] != '\0' && out_idx < sizeof(buf) - 1;)
    {
        if((u8)raw[i] == 0xE2 && (u8)raw[i+1] == 0x96 && (u8)raw[i+2] == 0x81)
        {
            buf[out_idx++] = ' ';
            i += 3;
        }
        else
        {
            buf[out_idx++] = raw[i++];
        }
    }
    buf[out_idx] = '\0';
    return buf;
}

u32 tokenizer_encode(const Tokenizer *tok, const char *text, bool bos, bool eos, u32 *out_ids, u32 max_ids)
{
    if(!tok || !out_ids || max_ids == 0) return 0;

    u32 count = 0;
    if(bos && count < max_ids)
        out_ids[count++] = 1;       // <s>

    if(text && text[0] != '\0' && count < max_ids)
    {
        size_t text_len = strlen(text);
        size_t norm_cap = text_len * 3 + 4;
        char* norm = (char*)malloc(norm_cap);
        if(!norm) return count;

        // SentencePiece insert _ (0xE2 | 0x96 | 0x81)
        size_t n_len = 0;
        memcpy(norm + n_len, "\xE2\x96\x81", 3);
        n_len += 3;

        for(size_t i = 0; i < text_len; i++)
        {
            if(text[i] == ' ')
            {
                memcpy(norm + n_len, "\xE2\x96\x81", 3);
                n_len += 3;
            }
            else 
            {
                norm[n_len++] = text[i];
            }
        }
        norm[n_len] = '\0';


        BpeSym* syms = (BpeSym*)calloc(n_len + 1, sizeof(BpeSym));
        if(!syms)
        {
            free(norm);
            return count;
        }

        u32 n_syms = 0;
        for(size_t i = 0; i < n_len;)
        {
            u32 clen = utf8_char_len((u8)norm[i]);
            if(i + clen > n_len) clen = (u32)(n_len - i);
            memcpy(syms[n_syms].str, norm + i, clen);
            syms[n_syms].str[clen] = '\0';
            syms[n_syms].len = clen;
            n_syms++;
            i += clen;
        }

        while(n_syms >= 2)
        {
            f32 best_score = -1e30f;
            int best_idx = -1;
            char merged[128];

            for(u32 i = 0; i + 1 < n_syms; i++)
            {
                u32 l1 = syms[i].len;
                u32 l2 = syms[i + 1].len;
                if(l1 + l2 >= sizeof(merged)) continue;

                memcpy(merged, syms[i].str, l1);
                memcpy(merged + l1, syms[i+1].str, l2);
                merged[l1 + l2] = '\0';

                int id = lookup_vocab(tok, merged);
                if(id >= 0)
                {
                    f32 sc = tok->scores ? tok->scores[id] : (f32)(l1 + l2);
                    if(sc > best_score)
                    {
                        best_score = sc;
                        best_idx = (int)i;
                    }
                }
            }

            if(best_idx < 0) break;

            u32 idx = (u32)best_idx;
            memcpy(syms[idx].str + syms[idx].len, syms[idx+1].str, syms[idx + 1].len + 1);
            syms[idx].len += syms[idx + 1].len;

            for(u32 j = idx + 1; j + 1 < n_syms; j++)
                syms[j] = syms[j + 1];
            n_syms--;            
        }

        for(u32 i = 0; i < n_syms && count < max_ids; i++)
        {
            int id = lookup_vocab(tok, syms[i].str);
            if(id >= 0)
            {
                out_ids[count++] = (u32)id;
            }
            else 
            {
                for(u32 b = 0; b < syms[i].len && count < max_ids; b++)
                {
                    char hex[8];
                    snprintf(hex, sizeof(hex), "<0x%02X>", (u8)syms[i].str[b]);
                    int bid = lookup_vocab(tok, hex);
                    if(bid >= 0) out_ids[count++] = (u32)bid;
                }
            }
        }

        free(syms);
        free(norm);
    }

    if (eos && count < max_ids)
    {
        out_ids[count++] = 2;   // </s>
    }
    return count;

}

