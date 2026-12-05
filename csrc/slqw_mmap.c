/* SPDX-License-Identifier: Apache-2.0 */
#define _GNU_SOURCE
#include "sili_vertical.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static uint32_t read_u32_le(const uint8_t *p) {
    return ((uint32_t)p[0])
         | ((uint32_t)p[1] << 8)
         | ((uint32_t)p[2] << 16)
         | ((uint32_t)p[3] << 24);
}

static uint64_t read_u64_le(const uint8_t *p) {
    uint64_t lo = (uint64_t)read_u32_le(p);
    uint64_t hi = (uint64_t)read_u32_le(p + 4);
    return lo | (hi << 32);
}

static int u64_range_valid(uint64_t offset, uint64_t length, uint64_t limit) {
    if (offset > limit) {
        return 0;
    }
    if (length > limit - offset) {
        return 0;
    }
    return 1;
}

uint32_t sv_crc32_ieee(const uint8_t *data, size_t len) {
    uint32_t crc = 0xFFFFFFFFU;
    if (data == NULL && len > 0) {
        return 0U;
    }
    for (size_t i = 0; i < len; ++i) {
        crc ^= (uint32_t)data[i];
        for (int b = 0; b < 8; ++b) {
            uint32_t mask = (uint32_t)(-(int32_t)(crc & 1U));
            crc = (crc >> 1) ^ (0xEDB88320U & mask);
        }
    }
    return ~crc;
}

uint32_t sv_iris_fmix32(uint32_t h) {
    h ^= h >> 16;
    h *= 0x85EBCA6BU;
    h ^= h >> 13;
    h *= 0xC2B2AE35U;
    h ^= h >> 16;
    return h;
}

/* Walk every path segment with O_DIRECTORY|O_NOFOLLOW and open final leaf with
 * O_RDONLY|O_NOFOLLOW|O_NONBLOCK|O_CLOEXEC so neither ancestor nor leaf symlinks
 * can bypass fail-closed regular-file verification. */
static int open_regular_nofollow_walk(const char *path, int *out_fd) {
    if (path == NULL || path[0] == '\0' || out_fd == NULL) {
        return SV_ERR_INVALID_ARG;
    }
    *out_fd = -1;

    int dirfd = -1;
    const char *p = path;
    if (*p == '/') {
        dirfd = open("/", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        while (*p == '/') {
            ++p;
        }
    } else {
        dirfd = open(".", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    }
    if (dirfd < 0) {
        return SV_ERR_OPEN_FAILED;
    }
    if (*p == '\0') {
        close(dirfd);
        return SV_ERR_NOT_REGULAR;
    }

    char seg[NAME_MAX + 1];
    for (;;) {
        const char *slash = strchr(p, '/');
        size_t slen = (slash == NULL) ? strlen(p) : (size_t)(slash - p);
        if (slen == 0 || slen > NAME_MAX) {
            close(dirfd);
            return SV_ERR_INVALID_ARG;
        }
        memcpy(seg, p, slen);
        seg[slen] = '\0';

        const char *rest = (slash == NULL) ? "" : slash;
        while (*rest == '/') {
            ++rest;
        }
        int is_leaf = (*rest == '\0');
        if (slash != NULL && is_leaf) {
            /* Trailing slash on a regular file path is invalid. */
            close(dirfd);
            return SV_ERR_NOT_REGULAR;
        }

        if (!is_leaf) {
            if (strcmp(seg, ".") == 0) {
                p = rest;
                continue;
            }
            if (strcmp(seg, "..") == 0) {
                /* Reject parent traversal in hardened vertical reader? Allow only safe dirfd walk via openat. */
                int next_fd = openat(dirfd, "..", O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
                close(dirfd);
                if (next_fd < 0) {
                    return (errno == ELOOP) ? SV_ERR_SYMLINK : SV_ERR_OPEN_FAILED;
                }
                dirfd = next_fd;
                p = rest;
                continue;
            }
            int next_fd = openat(dirfd, seg, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
            close(dirfd);
            if (next_fd < 0) {
                return (errno == ELOOP) ? SV_ERR_SYMLINK : SV_ERR_OPEN_FAILED;
            }
            dirfd = next_fd;
            p = rest;
        } else {
            int fd = openat(dirfd, seg, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
            int err = errno;
            close(dirfd);
            if (fd < 0) {
                return (err == ELOOP) ? SV_ERR_SYMLINK : SV_ERR_OPEN_FAILED;
            }
            *out_fd = fd;
            return SV_OK;
        }
    }
}

static int parse_slqw4_header(const uint8_t *raw, uint64_t file_size, sv_slqw_header_t *hdr) {
    if (raw == NULL || hdr == NULL) {
        return SV_ERR_INVALID_ARG;
    }
    memset(hdr, 0, sizeof(*hdr));

    /* 21 x uint32_t at offset 0..83 */
    hdr->magic                 = read_u32_le(raw + 0);
    hdr->version               = read_u32_le(raw + 4);
    hdr->header_bytes          = read_u32_le(raw + 8);
    hdr->sku_id                = read_u32_le(raw + 12);
    hdr->flags                 = read_u32_le(raw + 16);
    hdr->num_layers            = read_u32_le(raw + 20);
    hdr->hidden_size           = read_u32_le(raw + 24);
    hdr->vocab_size            = read_u32_le(raw + 28);
    hdr->num_experts           = read_u32_le(raw + 32);
    hdr->top_k                 = read_u32_le(raw + 36);
    hdr->moe_intermediate_size = read_u32_le(raw + 40);
    hdr->hc_count              = read_u32_le(raw + 44);
    hdr->hc_lowrank            = read_u32_le(raw + 48);
    hdr->ple_layer_idx         = read_u32_le(raw + 52);
    hdr->ple_num_heads         = read_u32_le(raw + 56);
    hdr->ple_head_dim          = read_u32_le(raw + 60);
    hdr->bos_token_id          = read_u32_le(raw + 64);
    hdr->eos_token_id          = read_u32_le(raw + 68);
    hdr->routed_vram_experts   = read_u32_le(raw + 72);
    hdr->routed_cpu_experts    = read_u32_le(raw + 76);
    hdr->num_tensors           = read_u32_le(raw + 80);

    /* 4 x uint64_t at offset 84..115 */
    hdr->manifest_offset       = read_u64_le(raw + 84);
    hdr->manifest_bytes        = read_u64_le(raw + 92);
    hdr->payload_offset        = read_u64_le(raw + 100);
    hdr->payload_bytes         = read_u64_le(raw + 108);

    /* 4 x uint32_t at offset 116..131 */
    hdr->payload_crc32         = read_u32_le(raw + 116);
    hdr->iris_step_fmix32      = read_u32_le(raw + 120);
    hdr->iris_full_fmix32      = read_u32_le(raw + 124);
    hdr->manifest_crc32        = read_u32_le(raw + 128);

    /* 32 B SHA-256 at offset 132..163 */
    memcpy(hdr->payload_sha256, raw + 132, 32);

    /* 92 B trailer at offset 164..255:
     *   - v4: strictly all zero
     *   - v5: 8 x uint32_t universal routing metadata at 164..195, then 60 B strictly zero at 196..255 */
    if (hdr->magic != SV_SLQW_MAGIC) {
        return SV_ERR_BAD_MAGIC;
    }
    if (hdr->version != SV_SLQW_VERSION_V4 && hdr->version != SV_SLQW_VERSION_V5) {
        return SV_ERR_BAD_VERSION;
    }
    if (hdr->header_bytes != SV_SLQW_HEADER_SIZE) {
        return SV_ERR_BAD_HEADER;
    }
    if (hdr->sku_id < 1U || hdr->sku_id > 3U) {
        return SV_ERR_BAD_HEADER;
    }
    size_t reserved_start = 164U;
    if (hdr->version == SV_SLQW_VERSION_V5) {
        hdr->family_id            = read_u32_le(raw + 164);
        hdr->attn_mask            = read_u32_le(raw + 168);
        hdr->ssm_kind             = read_u32_le(raw + 172);
        hdr->ffn_act              = read_u32_le(raw + 176);
        hdr->n_global_attn_layers = read_u32_le(raw + 180);
        hdr->n_ssm_layers         = read_u32_le(raw + 184);
        hdr->swa_window           = read_u32_le(raw + 188);
        hdr->global_head_dim      = read_u32_le(raw + 192);
        if (hdr->family_id < 1U || hdr->family_id > SV_FAMILY_MAX) {
            return SV_ERR_BAD_HEADER;
        }
        if ((hdr->attn_mask & ~SV_ATTN_MASK_VALID) != 0U) {
            return SV_ERR_BAD_HEADER;
        }
        if (hdr->ssm_kind > SV_SSM_MAMBA2) {
            return SV_ERR_BAD_HEADER;
        }
        if (hdr->ffn_act < SV_ACT_SILU || hdr->ffn_act > SV_ACT_CLAMPED_SWIGLU) {
            return SV_ERR_BAD_HEADER;
        }
        /* Cross-family layer invariant: n_global_attn_layers + n_ssm_layers <= num_layers (overflow-safe). */
        if ((uint64_t)hdr->n_global_attn_layers + (uint64_t)hdr->n_ssm_layers > (uint64_t)hdr->num_layers) {
            return SV_ERR_BAD_HEADER;
        }
        /* Fail-closed MLA compressed-KV contract: GLOBAL | K_EQ_V | MLA (0x25), positive global_head_dim and n_global_attn_layers. */
        if (hdr->family_id == SV_FAMILY_EKA1_MLA_LATENT_MOE ||
            (hdr->attn_mask & SV_ATTN_MASK_MLA) != 0U) {
            const uint32_t req_mla = SV_ATTN_MASK_GLOBAL | SV_ATTN_MASK_K_EQ_V | SV_ATTN_MASK_MLA;
            if ((hdr->attn_mask & req_mla) != req_mla ||
                hdr->global_head_dim == 0U ||
                hdr->n_global_attn_layers == 0U) {
                return SV_ERR_BAD_HEADER;
            }
        }
        reserved_start = 196U;
    }
    for (size_t i = reserved_start; i < SV_SLQW_HEADER_SIZE; ++i) {
        if (raw[i] != 0U) {
            return SV_ERR_BAD_HEADER;
        }
    }

    /* Strict overflow-safe layout bounds checks */
    if (hdr->manifest_offset != SV_SLQW_V4_HEADER_SIZE) {
        return SV_ERR_BAD_BOUNDS;
    }
    if (hdr->manifest_bytes == 0ULL || hdr->manifest_bytes > SV_SLQW_MAX_JSON_BYTES) {
        return SV_ERR_BAD_BOUNDS;
    }
    if (!u64_range_valid(hdr->manifest_offset, hdr->manifest_bytes, file_size)) {
        return SV_ERR_OVERFLOW;
    }
    uint64_t manifest_end = hdr->manifest_offset + hdr->manifest_bytes;
    if (hdr->payload_offset < manifest_end || (hdr->payload_offset % 64ULL) != 0ULL) {
        return SV_ERR_BAD_BOUNDS;
    }
    uint64_t pad_len = hdr->payload_offset - manifest_end;
    if (pad_len >= 64ULL) {
        return SV_ERR_BAD_BOUNDS;
    }
    if (!u64_range_valid(hdr->payload_offset, hdr->payload_bytes, file_size)) {
        return SV_ERR_OVERFLOW;
    }
    if (hdr->payload_offset + hdr->payload_bytes != file_size) {
        return SV_ERR_BAD_BOUNDS;
    }

    return SV_OK;
}

int sv_slqw_open(const char *path, sv_slqw_mmap_t *out) {
    if (path == NULL || out == NULL) {
        return SV_ERR_INVALID_ARG;
    }
    memset(out, 0, sizeof(*out));
    out->fd = -1;

    int fd = -1;
    int rc = open_regular_nofollow_walk(path, &fd);
    if (rc != SV_OK) {
        return rc;
    }

    struct stat st;
    if (fstat(fd, &st) != 0) {
        close(fd);
        return SV_ERR_OPEN_FAILED;
    }
    if (!S_ISREG(st.st_mode)) {
        close(fd);
        return SV_ERR_NOT_REGULAR;
    }
    if (st.st_size < (off_t)SV_SLQW_V4_HEADER_SIZE) {
        close(fd);
        return SV_ERR_BAD_BOUNDS;
    }
    uint64_t file_size = (uint64_t)st.st_size;
    if (file_size > SV_SLQW_MAX_FILE_BYTES) {
        close(fd);
        return SV_ERR_OVERFLOW;
    }

    /* Read and validate 256-byte header via pread before mmap */
    uint8_t hdr_raw[SV_SLQW_V4_HEADER_SIZE];
    ssize_t nread = pread(fd, hdr_raw, SV_SLQW_V4_HEADER_SIZE, 0);
    if (nread != (ssize_t)SV_SLQW_V4_HEADER_SIZE) {
        close(fd);
        return SV_ERR_BAD_HEADER;
    }

    sv_slqw_header_t hdr;
    rc = parse_slqw4_header(hdr_raw, file_size, &hdr);
    if (rc != SV_OK) {
        close(fd);
        return rc;
    }

    /* Re-verify regular file size post-pread (TOCTOU guard) */
    struct stat st2;
    if (fstat(fd, &st2) != 0 || !S_ISREG(st2.st_mode) ||
        st2.st_ino != st.st_ino || st2.st_dev != st.st_dev ||
        (uint64_t)st2.st_size != file_size) {
        close(fd);
        return SV_ERR_BAD_BOUNDS;
    }

    void *mapped = mmap(NULL, (size_t)file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapped == MAP_FAILED) {
        close(fd);
        return SV_ERR_MMAP_FAILED;
    }

    const uint8_t *base = (const uint8_t *)mapped;

    /* Verify alignment padding bytes between manifest_end and payload_offset are zero */
    uint64_t manifest_end = hdr.manifest_offset + hdr.manifest_bytes;
    for (uint64_t i = manifest_end; i < hdr.payload_offset; ++i) {
        if (base[i] != 0U) {
            munmap(mapped, (size_t)file_size);
            close(fd);
            return SV_ERR_BAD_HEADER;
        }
    }

    /* Verify manifest IEEE CRC-32 */
    uint32_t actual_mcrc = sv_crc32_ieee(base + hdr.manifest_offset, (size_t)hdr.manifest_bytes);
    if (actual_mcrc != hdr.manifest_crc32) {
        munmap(mapped, (size_t)file_size);
        close(fd);
        return SV_ERR_BAD_CRC32;
    }

    out->fd = fd;
    out->base = (uint8_t *)mapped;
    out->file_size = file_size;
    out->hdr = hdr;
    return SV_OK;
}

void sv_slqw_close(sv_slqw_mmap_t *m) {
    if (m == NULL) {
        return;
    }
    if (m->base != NULL && m->file_size > 0ULL) {
        munmap(m->base, (size_t)m->file_size);
    }
    if (m->fd >= 0) {
        close(m->fd);
    }
    memset(m, 0, sizeof(*m));
    m->fd = -1;
}

int sv_slqw_verify_payload_crc32(const sv_slqw_mmap_t *m) {
    if (m == NULL || m->base == NULL) {
        return SV_ERR_INVALID_ARG;
    }
    if (!u64_range_valid(m->hdr.payload_offset, m->hdr.payload_bytes, m->file_size)) {
        return SV_ERR_OVERFLOW;
    }
    uint32_t actual = sv_crc32_ieee(m->base + m->hdr.payload_offset, (size_t)m->hdr.payload_bytes);
    return (actual == m->hdr.payload_crc32) ? SV_OK : SV_ERR_BAD_CRC32;
}

const uint8_t *sv_slqw_slice_ptr(const sv_slqw_mmap_t *m, uint64_t offset, uint64_t length) {
    if (m == NULL || m->base == NULL) {
        return NULL;
    }
    if (!u64_range_valid(offset, length, m->file_size)) {
        return NULL;
    }
    return m->base + offset;
}

static int align_page_bounds(
    uint64_t file_size, uint64_t offset, uint64_t length,
    uint64_t *aligned_off, uint64_t *aligned_len) {
    if (length == 0ULL) {
        if (offset > file_size) {
            return SV_ERR_BAD_BOUNDS;
        }
        length = file_size - offset;
    }
    if (!u64_range_valid(offset, length, file_size)) {
        return SV_ERR_OVERFLOW;
    }
    long ps = sysconf(_SC_PAGESIZE);
    uint64_t page_size = (ps > 0) ? (uint64_t)ps : 4096ULL;
    uint64_t a_off = (offset / page_size) * page_size;
    uint64_t end = offset + length;
    if (end < offset) {
        return SV_ERR_OVERFLOW;
    }
    *aligned_off = a_off;
    *aligned_len = end - a_off;
    return SV_OK;
}

int sv_slqw_prefetch_range(const sv_slqw_mmap_t *m, uint64_t offset, uint64_t length) {
    if (m == NULL || m->base == NULL) {
        return SV_ERR_INVALID_ARG;
    }
    uint64_t a_off = 0, a_len = 0;
    int rc = align_page_bounds(m->file_size, offset, length, &a_off, &a_len);
    if (rc != SV_OK) {
        return rc;
    }
    if (a_len == 0ULL) {
        return SV_OK;
    }
    if (madvise(m->base + a_off, (size_t)a_len, MADV_WILLNEED) != 0) {
        return SV_ERR_ADVISE_FAILED;
    }
    return SV_OK;
}

int sv_slqw_drop_page_cache(const sv_slqw_mmap_t *m, uint64_t offset, uint64_t length) {
    if (m == NULL || m->base == NULL || m->fd < 0) {
        return SV_ERR_INVALID_ARG;
    }
    uint64_t a_off = 0, a_len = 0;
    int rc = align_page_bounds(m->file_size, offset, length, &a_off, &a_len);
    if (rc != SV_OK) {
        return rc;
    }
    if (a_len == 0ULL) {
        return SV_OK;
    }
    /* First drop process PTEs so subsequent touches must consult OS page cache */
    if (madvise(m->base + a_off, (size_t)a_len, MADV_DONTNEED) != 0) {
        return SV_ERR_ADVISE_FAILED;
    }
    /* Then instruct Linux VFS to evict clean file-backed pages from page cache (no root needed) */
    int fadv_rc = posix_fadvise(m->fd, (off_t)a_off, (off_t)a_len, POSIX_FADV_DONTNEED);
    if (fadv_rc != 0) {
        return SV_ERR_ADVISE_FAILED;
    }
    return SV_OK;
}

int sv_slqw_touch_pages_sum(
    const sv_slqw_mmap_t *m, uint64_t offset, uint64_t length, uint64_t *out_checksum) {
    if (m == NULL || m->base == NULL || out_checksum == NULL) {
        return SV_ERR_INVALID_ARG;
    }
    if (length == 0ULL) {
        if (offset > m->file_size) {
            return SV_ERR_BAD_BOUNDS;
        }
        length = m->file_size - offset;
    }
    if (!u64_range_valid(offset, length, m->file_size)) {
        return SV_ERR_OVERFLOW;
    }
    long ps = sysconf(_SC_PAGESIZE);
    uint64_t step = (ps > 0) ? (uint64_t)ps : 4096ULL;
    const volatile uint8_t *p = m->base + offset;
    uint64_t acc = 0ULL;
    for (uint64_t i = 0; i < length; i += step) {
        acc += (uint64_t)p[i];
    }
    if (length > 0ULL) {
        acc += (uint64_t)p[length - 1ULL];
    }
    *out_checksum = acc;
    return SV_OK;
}
