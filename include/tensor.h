#pragma once


#include "common.h"

/**
 * @brief Multi-dimensional tensor with contiguous row-major storage. 
 */
typedef struct
{
    u32 dims[4];            ///< Size of each dimension (supports up to 4 dims)
    u32 ndim;               ///< Number of valid dimensions (1 = vector, 2 = matrix, ...)
    u32 size;               ///< Total number of elements (product of dims[0..ndim-1])
    f32* data;              ///< Pointer to the contiguous f32 data buffer 
} Tensor;

/**
 * @brief Allocate and zero-initialize a new tensor.
 *
 * @param[in] ndim Number of target dimensions (1 = vector, 2 = matrix, ...) 
 * @param[in] dims Array storing length of each dimension  
 * @return Pointer to the newly created Tensor, or NULL on allocation failure
 *
 * @note The caller owns the returned tensor and must release it with tensor_free()
 */
Tensor* tensor_create(u32 ndim, u32* dims);

/**
 * @brief Free a tensor and its underlying data buffer. 
 *
 * @param[in] t Tensor to release, May be NULL(no-op)
 */
void tensor_free(Tensor* t);

/**
 * @brief Compute the matrix product: C = A x B 
 *
 * @param[in] A  First input matrix (shape m x k) 
 * @param[in] B  Second input matrix (shape k x n)
 * @param[out] C Pre-allocated output tensor for the result (shape m x n)
 *
 * @note C must be allocated in advance with matching dimensions(m x n)
 */
void tensor_matmul(Tensor* A, Tensor* B, Tensor* C);

/**
 * @brief Compute the element-wise vector addition: out = a + b 
 *
 * @param[out] out Output vector holding the result (length n) 
 * @param[in] a    First input vector (length n)
 * @param[in] b    Second input vector (length n) 
 * @param[in] n    Number of elements in each vector 
 *
 * @note out must be Pre-allocated and may alias a or b 
 */
void vec_add(f32* out, const f32* a, const f32* b, u32 n);


/**
 * @brief Compute the vector scale: out = a * s 
 *
 * @param[out] out Output vector holding the result (length n) 
 * @param[in] a    Input vector to be scaled (length n) 
 * @param[in] s    Scalar multiplier applied to each element 
 * @param[in] n    Number of elements in the vector 
 *
 * @note out must be Pre-allocated and may alias a 
 */
void vec_scale(f32* out, const f32* a, f32 s, u32 n);

/**
 * @brief In-place numerically stable softmax  
 *
 * @param[in, out] x Vector to normalize, overwritten with probabilities
 * @param[in]      n Number of elements 
 *
 * @note Uses max subtraction: x[i] = exp(x[i] - max) / sum(exp(x - max))
 */
void softmax(f32* x, u32 n);

/**
 * @brief GGUF-style linear projection: y = W * x  
 *
 * @param[out] y     Output vector [n_out] 
 * @param[in]  x     Input vector [n_in]
 * @param[in]  w     Weight in GGUF layout: w[j * n_in + 1] is (output j, input i)
 * @param[in]  n_in  Input dimension 
 * @param[in]  n_out Output dimension 
 */
void linear(f32* y, const f32* x, const f32* w, u32 n_in, u32 n_out);

