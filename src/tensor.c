#include <pmmintrin.h>
#include <stdlib.h>
#include <math.h>
#include <immintrin.h>
#include <xmmintrin.h>

#include "tensor.h"

// Horizontal sum of 8 floats 
static inline f32 hsum_avx2(__m256 v)
{
    __m128 low = _mm256_castps256_ps128(v);
    __m128 high = _mm256_extractf128_ps(v, 1);

    __m128 sum = _mm_add_ps(low, high);

    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);

    return _mm_cvtss_f32(sum);
}

Tensor* tensor_create(u32 ndim, u32* dims)
{
    Tensor* t = (Tensor*)malloc(sizeof(Tensor));
    t->ndim = ndim;
    t->size = 1;

    // Copy shape and compute total element count (product of all dims)
    for (u32 i = 0; i < ndim; i++)
    {
        t->dims[i] = dims[i];
        t->size *= dims[i];
    }

    // calloc zero-initializes the buffer, so a new tensor starts at all zeros.
    t->data = (f32*)calloc(t->size, sizeof(f32));
    return t;
}

void tensor_free(Tensor* t)
{
    // Guard against NULL so we don't dereference t->data on a null pointer 
    if(t != NULL)
    {
        free(t->data);  // free the data buffer first 
        free(t);        // then free the struct itself
    }
}

void tensor_matmul(Tensor* A, Tensor *B, Tensor *C)
{
    u32 m = A->dims[0];
    u32 k = A->dims[1];
    u32 n = B->dims[1];

    for(u32 i = 0; i < m; i++)
    {
        u32 j = 0;

        for(; n - j >= 8; j+=8)
        {
            __m256 vsum = _mm256_setzero_ps();

            for(u32 l = 0; l < k; l++)
            {
                __m256 va = _mm256_set1_ps(A->data[i * k + l]);
                __m256 vb = _mm256_loadu_ps(B->data + l * n + j);

                vsum = _mm256_fmadd_ps(va, vb, vsum);
            }

            _mm256_storeu_ps(C->data + i * n + j, vsum);
        }

        // Processing remaining elements
        for(; j < n; j++)
        {
            f32 dot_sum = 0.0f;
            for(u32 l = 0; l < k; l++)
                dot_sum += A->data[i * k + l] * B->data[l * n +j];
            C->data[i * n + j] = dot_sum;
        }
    }
}

void vec_add(f32 *out, const f32 *a, const f32 *b, u32 n)
{
    size_t i = 0;

    // Process 8 floats at a time 
    for(; i + 8 <= n; i += 8)
    {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);

        __m256 result = _mm256_add_ps(va, vb);
        _mm256_storeu_ps(out + i, result);
    }
    
    // Process remaining elements 
    for(; i < n; i++)
        out[i] = a[i] + b[i];
}

void vec_scale(f32 *out, const f32 *a, f32 s, u32 n)
{
    size_t i = 0;

    // Broadcast scalar to 8 floats 
    __m256 vs = _mm256_set1_ps(s);

    for(; i + 8 < n; i += 8)
    {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 result = _mm256_mul_ps(va, vs);
        _mm256_storeu_ps(out + i, result);
    }

    // Process remaning elements 
    for (; i < n; i++)
        out[i] = a[i] * s;
}   

void softmax(f32 *x, u32 n)
{
    if(n == 0) return;

    // Step 1. Find the max so expf() cannot overflow 
    f32 max = x[0];
    for(u32 i = 0; i < n; i++)
        if (x[i] > max) max = x[i];

    // Step 2. exp(x_i - max) and accumulate the denominator
    f32 sum = 0.0f;
    for(u32 i = 0; i < n; i++)
    {
        x[i] = expf(x[i] - max);
        sum += x[i];
    }

    // Step 3. Normalize so the vector sums to 1
    f32 inv_sum = 1.0f / sum;
    for(u32 i = 0; i < n; i++)
        x[i] *= inv_sum;
}

void linear(f32 *y, const f32 *x, const f32 *w, u32 n_in, u32 n_out)
{
    for(u32 j = 0; j < n_out; j++)
    {
        const f32* row = w + (size_t)j * n_in;

        __m256 vsum = _mm256_setzero_ps();

        size_t i = 0;

        for(; i + 8 <= n_in; i+=8)
        {
            __m256 vw = _mm256_loadu_ps(row + i);
            __m256 vx = _mm256_loadu_ps(x + i);

            vsum = _mm256_fmadd_ps(vw, vx, vsum);
        }

        f32 sum = hsum_avx2(vsum);

        for(; i < n_in; i++)
            sum += row[i] * x[i];

        y[j] = sum;
    }
}

