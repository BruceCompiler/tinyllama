#pragma once

#include "common.h"

#define QK_K 256
#define K_SCALE_SIZE 12 
#define Q6_K_SCALE_GROUP 16

typedef struct
{
    u16 d;                      ///< Super-block scale (fp16)
    u16 dmin;                   ///< Super-block min (fp16)
    u8 scales[K_SCALE_SIZE];    ///< Sub-block scales/mins packed 
    u8 qs[QK_K/2];              ///< 4-bit weights packed (128 bytes)
} block_q4_K;

typedef struct 
{
    u8 ql[QK_K / 2];                    ///< Low 4 bits of 6-bit weights (128 bytes)
    u8 qh[QK_K / 4];                    ///< High 2 bits of 6-bit weights (64 bytes)
    i8 scales[QK_K / Q6_K_SCALE_GROUP];  ///< Signed 8-bit scales per 16 elements 
    u16 d;                              ///< Super-block scale(fp16)
} block_q6_K;


void dequant_q4_k(f32* dst, const void* src, u64 n_element);

void dequant_q6_k(f32* dst, const void* src, u64 n_element);
