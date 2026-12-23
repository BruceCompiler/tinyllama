#pragma once

#include <stddef.h>

#include "common.h"

/**
 * @brief GGUF v3 file header layout.
 *  
 * Contains essential identifiers and counts for parsing the model file. 
 */
typedef struct 
{
    u32 magic;             ///< Magic number for format validation
    u32 version;           ///< Format version identifier 
    u64 n_tensor;          ///< Number of tensor entries in file 
    u64 n_metadata;        ///< Number of metadata key-value pairs 
} GGUFHeader;

#define GGUF_MAX_DIMS 4 

/**
 * @brief Length-prefixed string representation in GGUF file.
 *
 * Stores strings as length-data pair rather than null-terminated
 */
typedef struct 
{
    u64 len;                ///< Length of the string in bytes 
    char* ptr;              ///< Pointer to string data (not null-terminated)
} GGUFString;

/**
 * @brief Tensor metadata entry in GGUF file.
 *
 * Describe tensor name, shape, data type, and byte offset in data region
 */
typedef struct 
{
    GGUFString   name;                   ///< Tensor name (heap allocated)
    u32          n_dims;                 ///< Number of dimensions(1-4)
    u64          dims[GGUF_MAX_DIMS];    ///< Shape in each dimension 
    u32          type;                   ///< Data type tag (GGMLType)
    u64          offset;                 ///< Offset within tensor data region 
} GGUFTensorInfo;

/// Container for all supported GGUF value types.
typedef union 
{
    u8 uint8;
    i8 int8;
    u16 uint16;
    i16 int16;
    u32 uint32;
    i32 int32;
    u64 uint64;
    i64 int64;
    f32 float32;
    f64 float64;
    bool bool_;
    GGUFString string;
    struct{
        u32 type;
        u64 len;
        void* data;
    } arr;
} GGUFValue;

/**
 * @brief Metadata key-value pair in GGUF file. 
 *
 * Stores key name, type tag, and corresponding value payload. 
 */
typedef struct 
{
    GGUFString  key;            ///< Metadata entry key name 
    u32         type;           ///< Value type tag (GGUFTypeValue) 
    GGUFValue   value;          ///< The actual value(scalar, string, or array)
} GGUFMetaKV;

/// GGUF tensor data type identifiers.
typedef enum
{
    GGML_TYPE_F32 = 0,
    GGML_TYPE_F16 = 1,
    GGML_TYPE_Q4_K = 12,
    GGML_TYPE_Q6_K = 14,
} GGMLType;

/// GGUF metadata value type identifiers. 
typedef enum 
{
    GGUF_TYPE_UINT8     = 0,
    GGUF_TYPE_INT8      = 1,
    GGUF_TYPE_UINT16    = 2,
    GGUF_TYPE_INT16     = 3,
    GGUF_TYPE_UINT32    = 4,
    GGUF_TYPE_INT32     = 5,
    GGUF_TYPE_FLOAT32   = 6,
    GGUF_TYPE_BOOL      = 7,
    GGUF_TYPE_STRING    = 8,
    GGUF_TYPE_ARRAY     = 9,
    GGUF_TYPE_UINT64    = 10,
    GGUF_TYPE_INT64     = 11,
    GGUF_TYPE_FLOAT64   = 12,

} GGUFValueType;

/**
 * @brief Runtime handle for an opened GGUF model 
 *
 * Holds file mapping state, parsed header, metadata, and tensor descriptors
 */
typedef struct 
{
    int             fd;                     ///< Underlying fd (file descriptor)  
    void*           data;                   ///< mmap'd file contents  
    size_t          size;                   ///< Total file size in byte  
    GGUFHeader      hdr;                    ///< Parsed header fields  
    u64             tensor_data_offset;     ///< Byte offset where tensor data region begins  
    GGUFMetaKV*     metadata;               ///< Array of metadata key-value paris 
    GGUFTensorInfo* tensor;                 ///< Array of tensor descriptors 
} GGUFFile;

/**
 * @brief Map a GGUF file into memory and decode its header 
 *
 * @param[in]   path    Filesystem path to the model 
 * @param[out]  gf      Handle to initalize 
 * @return 0 on success, non-zero on error 
 *
 * @note The handle must be released with gguf_close() after use.
 * @note Only GGUF v3 files are supported.
 */
int gguf_open(const char* path, GGUFFile* gf);


/**
 * @brief Unmap memory and release fd (file descriptor)
 *
 * @param[in] gf Handle to clean up 
 *
 * @note Passing an already-closed handle is safe.
 * @note The handle becomes invalid after this call.
 */
void gguf_close(GGUFFile* gf);

/**
 * @brief Find metadata by name 
 *
 * @param[in] gf  Pointer to the GGUFFile structure  
 * @param[in] key Key to search 
 * @return Pointer to metadata entry, or NULL if not found 
 */
GGUFMetaKV* gguf_find_meta(GGUFFile* gf, const char* key);

/**
 * @brief Find a tensor by name 
 *
 * @param[in] gf   Pointer to the GGUFFile structure  
 * @param[in] name Tensor name to search for 
 * @return Pointer to GGUFTensorInfo if found, NULL otherwise 
 */
GGUFTensorInfo* gguf_find_tensor(GGUFFile* gf, const char* name);

/**
 * @brief Get pointer to tensor data 
 *
 * @param[in] gf Pointer to the GGUFFile structure  
 * @param[in] ti Pointer to GGUFTensorInfo
 * @return Pointer to the tensor data 
 */
void* gguf_get_tensor_data(GGUFFile* gf, GGUFTensorInfo* ti);

