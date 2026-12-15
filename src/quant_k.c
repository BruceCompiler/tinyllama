#include "quant_k.h"
#include <string.h>

static inline f32 fp16_to_fp32(u16 h)
{
    u32 sign = (u32)(h & 0x8000) << 16;
    u32 exp = (h >> 10) & 0x1F;
    u32 mant = h & 0x3FF;
    u32 f;

    if(exp == 0)
    {
        if(mant == 0)
        {
            f = sign;
        }
        else 
        {
            u32 e = 127 - 14;
            while((mant & 0x0400) == 0)
            {
                mant <<= 1;
                e--;
            }
            mant &= 0x03FF;
            f = sign | (e << 23) | (mant << 13);
        }
    } else if (exp == 31)
    {
        f = sign | 0x7F800000 | (mant << 13);
    }else 
    {
        f = sign | ((exp + 112) << 23) | (mant << 13);
    }

    f32 result;
    memcpy(&result, &f, 4);
    return result;
    
}

static inline void get_scale_min_k4(int j, const u8* q, u8* d, u8* m)
{
    if(j < 4)
    {
        *d = q[j] & 0x3F;
        *m = q[j + 4] & 0x3F;
    }
    else 
    {
        *d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}


void dequant_q4_k(f32 *dst, const void *src, u64 n_element)
{
    const u64 n_blocks = n_element / QK_K;
    const block_q4_K* blocks = (const block_q4_K*)src;

    for(u64 i = 0; i < n_blocks; i++)
    {
        const block_q4_K* b = &blocks[i];
        f32* out = dst + i * QK_K;

        const f32 d = fp16_to_fp32(b->d);
        const f32 dmin = fp16_to_fp32(b->dmin);

        const u8* q = b->qs;

        for(int j = 0; j < QK_K / 64; j++)
        {
            u8 sc0, m0, sc1, m1;
            get_scale_min_k4(2 * j + 0, b->scales, &sc0, &m0);
            get_scale_min_k4(2 * j + 1, b->scales, &sc1, &m1);

            const f32 d0 = d * sc0;
            const f32 min0 = dmin * m0;
            const f32 d1 = d * sc1;
            const f32 min1 = dmin * m1;

            for (int l = 0; l < 32; l++)
            {
                out[l] = d0 * (q[l] & 0x0F) - min0;
                out[l + 32] = d1 * (q[l] >> 4) - min1;
            }

            q += 32;
            out += 64;
        }
    }
}

void dequant_q6_k(f32 *dst, const void *src, u64 n_element)
{
    const u64 n_blocks = n_element / QK_K;
    const block_q6_K* blocks = (const block_q6_K*) src;

    for(u64 i = 0; i < n_blocks; i++)
    {
        const block_q6_K* b = &blocks[i];
        f32* y = dst + i * QK_K;

        const f32 d = fp16_to_fp32(b->d);

        const u8* ql = b->ql;
        const u8* qh = b->qh;
        const i8* sc = b->scales;

        for(int n = 0; n < 2; n++)
        {
            f32* y_n = y + n * 128;
            const u8* ql_n = ql + n * 64;   
            const u8* qh_n = qh + n * 32;
            const i8* sc_n = sc + n * 8;

            for (int l = 0; l < 32; l++)
            {
                const int is = l / Q6_K_SCALE_GROUP;

                const u8 q1_h = ((qh_n[l] >> 0) & 3) << 4;
                const u8 q2_h = ((qh_n[l] >> 2) & 3) << 4;
                const u8 q3_h = ((qh_n[l] >> 4) & 3) << 4;
                const u8 q4_h = ((qh_n[l] >> 6) & 3) << 4;

                const i8 q1 = (i8)((ql_n[l + 0] & 0x0F) | q1_h) - 32;
                const i8 q2 = (i8)((ql_n[l + 32] & 0x0F) | q2_h) - 32;
                const i8 q3 = (i8)((ql_n[l + 0] >> 4) | q3_h) - 32;
                const i8 q4 = (i8)((ql_n[l + 32] >> 4) | q4_h) - 32;

                y_n[l + 0] = d * (f32)sc_n[is + 0] * (f32)q1;
                y_n[l + 32] = d * (f32)sc_n[is + 2] * (f32)q2;
                y_n[l + 64] = d * (f32)sc_n[is + 4] * (f32)q3;
                y_n[l + 96] = d * (f32)sc_n[is + 6] * (f32)q4;
            }
        }
    }
}

