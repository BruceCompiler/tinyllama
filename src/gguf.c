#include <fcntl.h> // open, O_RDONLY
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h> // malloc
#include <string.h> // memset
#include <sys/mman.h>
#include <sys/stat.h> // fstat, struct stat
#include <unistd.h>   // close

#include "gguf.h"

/* ============ Internal Helpers ============ */

static u64 gguf_type_size(u32 t)
{
    switch (t)
    {
    case GGUF_TYPE_UINT8:
    case GGUF_TYPE_INT8:
    case GGUF_TYPE_BOOL:
        return 1;
    case GGUF_TYPE_UINT16:
    case GGUF_TYPE_INT16:
        return 2;
    case GGUF_TYPE_UINT32:
    case GGUF_TYPE_INT32:
    case GGUF_TYPE_FLOAT32:
        return 4;
    case GGUF_TYPE_UINT64:
    case GGUF_TYPE_INT64:
    case GGUF_TYPE_FLOAT64:
        return 8;
    default:
        return 0;
    }
}

static GGUFString gguf_read_string(u8** ptr)
{
    GGUFString str;
    str.len = *(u64*)(*ptr);
    *ptr += 8;

    str.ptr = (char*)(*ptr);
    *ptr += str.len;
    return str;
}

static bool gguf_string_eq(GGUFString* s, const char* cstr)
{
    size_t clen = strlen(cstr);
    return s->len == clen && memcmp(s->ptr, cstr, clen) == 0;
}

static void gguf_skip_value(u8** ptr, u32 type)
{
    if (type == GGUF_TYPE_STRING)
    {
        u64 len = *(u64*)(*ptr);
        *ptr += 8 + len;
    }
    else if (type == GGUF_TYPE_ARRAY)
    {
        u32 elem_type = *(u32*)(*ptr);
        u64 cnt = *(u64*)(*ptr + 4);
        *ptr += 12;

        u64 elem_size = gguf_type_size(elem_type);
        if (elem_size)
        {
            *ptr += cnt * elem_size;
        }
        else
        {
            for (u64 i = 0; i < cnt; i++)
                gguf_skip_value(ptr, elem_type);
        }
    }
    else
    {
        *ptr += gguf_type_size(type);
    }
}

/* ============ Parsing ============ */

static int gguf_parse_metadata(GGUFFile* gf, u8** ptr)
{
    gf->metadata = calloc(gf->hdr.n_metadata, sizeof(GGUFMetaKV));
    if (!gf->metadata) return -1;

    for (u64 i = 0; i < gf->hdr.n_metadata; i++)
    {
        GGUFMetaKV* kv = &gf->metadata[i];
        kv->key = gguf_read_string(ptr);
        kv->type = *(u32*)(*ptr);
        *ptr += 4;

        if (kv->type == GGUF_TYPE_STRING)
        {
            kv->value.string = gguf_read_string(ptr);
        }
        else if (kv->type == GGUF_TYPE_ARRAY)
        {
            kv->value.arr.type = *(u32*)(*ptr);
            kv->value.arr.len = *(u64*)(*ptr + 4);
            *ptr += 12;

            kv->value.arr.data = *ptr;

            u64 elem_size = gguf_type_size(kv->value.arr.type);
            if (elem_size)
            {
                *ptr += kv->value.arr.len * elem_size;
            }
            else
            {
                for (u64 j = 0; j < kv->value.arr.len; j++)
                    gguf_skip_value(ptr, kv->value.arr.type);
            }
        }
        else
        {
            memcpy(&kv->value, *ptr, gguf_type_size(kv->type));
            *ptr += gguf_type_size(kv->type);
        }
    }
    return 0;
}

static int gguf_parse_tensor(GGUFFile* gf, u8** ptr)
{
    gf->tensor = calloc(gf->hdr.n_tensor, sizeof(GGUFTensorInfo));
    if (!gf->tensor) return -1;

    for (u64 i = 0; i < gf->hdr.n_tensor; i++)
    {
        GGUFTensorInfo* ti = &gf->tensor[i];
        ti->name = gguf_read_string(ptr);
        ti->n_dims = *(u32*)(*ptr);
        *ptr += 4;

        for (u32 j = 0; j < ti->n_dims; j++)
        {
            ti->dims[j] = *(u64*)(*ptr);
            *ptr += 8;
        }
        ti->type = *(u32*)(*ptr);
        *ptr += 4;

        ti->offset = *(u64*)(*ptr);
        *ptr += 8;
    }
    u64 alignment = 32;
    GGUFMetaKV* align_kv = gguf_find_meta(gf, "general.alignment");
    if(align_kv && align_kv->type == GGUF_TYPE_UINT32 && align_kv->value.uint32 > 0)
        alignment = (u64)align_kv->value.uint32;
    u64 offset = *ptr - (u8*)gf->data;
    gf->tensor_data_offset = ((offset + alignment - 1) / alignment) * alignment;

    return 0;
}

/* ============ Public API =========== */

int gguf_open(const char* path, GGUFFile* gf)
{
    memset(gf, 0, sizeof(GGUFFile));
    gf->fd = -1;

    // Step 1. Open model file read-only
    gf->fd = open(path, O_RDONLY);
    if (gf->fd < 0)
    {
        fprintf(stderr, "GGUF Error: Cannot open file %s\n", path);
        return -1;
    }

    // Step 2. Get total file size via stat
    struct stat st;
    if (fstat(gf->fd, &st) != 0)
    {
        gguf_close(gf);
        return -1;
    }
    gf->size = st.st_size;

    // Step 3. Create read-only private mmap zero-copy mapping
    // Cast last argument to off_t to eliminate type warning
    gf->data = mmap(NULL, gf->size, PROT_READ, MAP_PRIVATE, gf->fd, (off_t)0);
    if (gf->data == MAP_FAILED)
    {
        gf->data = NULL;
        gguf_close(gf);
        fprintf(stderr, "GGUF Error: mmap mapping failed\n");
        return -1;
    }

    // Step 4. Copy header binary data from mapped memory
    memcpy(&gf->hdr, gf->data, sizeof(GGUFHeader));

    // Step 5. Validate GGUF magic signature
    if (gf->hdr.magic != GGUF_MAGIC)
    {
        gguf_close(gf);
        fprintf(stderr, "GGUF Error: Not a valid GGUF File(wrong magic)\n");
        return -1;
    }
    if (gf->hdr.version != 3)
    {
        gguf_close(gf);
        fprintf(stderr, "GGUF Error: Unsupported GGUF version %u (need v3)\n", gf->hdr.version);
        return -1;
    }

    u8* ptr = (u8*)gf->data + sizeof(GGUFHeader);
    if (gguf_parse_metadata(gf, &ptr) != 0)
    {
        gguf_close(gf);
        return -1;
    }
    if (gguf_parse_tensor(gf, &ptr) != 0)
    {
        gguf_close(gf);
        return -1;
    }
    return 0;
}

void gguf_close(GGUFFile* gf)
{
    if (!gf) return;

    free(gf->metadata);
    free(gf->tensor);

    // Release mmap virtual memory
    if (gf->data)
    {
        munmap(gf->data, gf->size);
        gf->data = NULL;
    }
    // Close file descriptor
    if (gf->fd >= 0)
    {
        close(gf->fd);
    }

    memset(gf, 0, sizeof(GGUFFile));
    gf->fd = -1;
}

GGUFMetaKV* gguf_find_meta(GGUFFile* gf, const char* key)
{
    for (u64 i = 0; i < gf->hdr.n_metadata; i++)
    {
        if (gguf_string_eq(&gf->metadata[i].key, key)) return &gf->metadata[i];
    }
    return NULL;
}

GGUFTensorInfo* gguf_find_tensor(GGUFFile* gf, const char* name)
{
    for (u64 i = 0; i < gf->hdr.n_tensor; i++)
    {
        if (gguf_string_eq(&gf->tensor[i].name, name)) return &gf->tensor[i];
    }
    return NULL;
}

void* gguf_get_tensor_data(GGUFFile* gf, GGUFTensorInfo* ti)
{
    return (u8*)gf->data + gf->tensor_data_offset + ti->offset;
}
