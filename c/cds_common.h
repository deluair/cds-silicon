#ifndef CDS_COMMON_H
#define CDS_COMMON_H

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define CDS_INPUT_MAGIC  0x3130303049534443ULL /* "CDSI0001" */
#define CDS_OUTPUT_MAGIC 0x313030304F534443ULL /* "CDSO0001" */
#define CDS_ABI_VERSION  1ULL

#define FLAG_NORMAL      0ULL
#define FLAG_MATH_PROBE  1ULL

/* Shared exact exit codes across cds_c, cds_c_simd, and cds_arm64 */
#define EXIT_OK            0
#define EXIT_USAGE         2
#define EXIT_OPEN_IN       3
#define EXIT_STAT_IN       4
#define EXIT_READ_IN       5
#define EXIT_ALIAS         6
#define EXIT_OPEN_OUT      7
#define EXIT_BAD_HEADER    8
#define EXIT_BAD_SIZE      9
#define EXIT_BAD_DOMAIN    10
#define EXIT_NONFINITE_IN  11
#define EXIT_NONFINITE_OUT 12
#define EXIT_WRITE_OUT     13
#define EXIT_NEG_HAZARD    14
#define EXIT_NO_CONVERGE   15
#define EXIT_MMAP          16
#define EXIT_CLOSE         17

#define MAX_CURVES     1000000ULL
#define MAX_INTERVALS  64ULL
#define MAX_PILLARS    8ULL
#define MIN_RATE       (-0.20)
#define MAX_RATE       (1.00)
#define MIN_SPREAD     (1e-7)
#define MAX_SPREAD     (2.0)
#define MAX_RECOVERY   (0.95)
#define MAX_COUPON     (1.0)
#define MAX_HAZARD     (10.0)
#define TAYLOR_THRESH  (0.05)

typedef struct {
    uint64_t magic;
    uint64_t version;
    uint64_t n_curves;
    uint64_t n_intervals;
    uint64_t n_pillars;
    uint64_t target_pillar;
    uint64_t flags;
    uint64_t reserved;
} CdsInputHeader;

typedef struct {
    uint64_t magic;
    uint64_t version;
    uint64_t n_curves;
    uint64_t n_pillars;
    uint64_t target_pillar;
    uint64_t flags;
    uint64_t elapsed_ticks;
    uint64_t timer_freq;
} CdsOutputHeader;

static inline int is_finite_f64(double x) {
    uint64_t u;
    memcpy(&u, &x, sizeof(u));
    return ((u >> 52) & 0x7FFULL) != 0x7FFULL;
}

static inline uint64_t read_cntvct(void) {
    uint64_t v;
    __asm__ __volatile__("isb\n\tmrs %0, cntvct_el0" : "=r"(v) :: "memory");
    return v;
}

static inline uint64_t read_cntfrq(void) {
    uint64_t v;
    __asm__ __volatile__("mrs %0, cntfrq_el0" : "=r"(v));
    return v;
}

static inline void pretouch_pages(void *buf, size_t len) {
    volatile uint8_t *p = (volatile uint8_t *)buf;
    for (size_t off = 0; off < len; off += 16384) {
        p[off] = 0;
    }
    if (len > 0) {
        p[len - 1] = 0;
    }
}

typedef struct {
    int in_fd;
    int out_fd;
    uint8_t *in_buf;
    size_t in_size;
    size_t in_map_len;
    CdsInputHeader hdr;
} CdsIoState;

/* Hardening Rules #1 & #2:
 * 1. Open input, fstat, read() loop into private MAP_PRIVATE|MAP_ANON copy.
 * 2. Open output with O_WRONLY|O_CREAT (NO O_TRUNC), fstat(out_fd) fail-closed,
 *    check (st_dev, st_ino) != input, ONLY THEN ftruncate(out_fd, 0).
 */
static int cds_io_open_and_load(const char *in_path, const char *out_path, CdsIoState *st) {
    memset(st, 0, sizeof(*st));
    st->in_fd = -1;
    st->out_fd = -1;

    int in_fd = open(in_path, O_RDONLY);
    if (in_fd < 0) return EXIT_OPEN_IN;
    st->in_fd = in_fd;

    struct stat in_sb;
    if (fstat(in_fd, &in_sb) != 0 || !S_ISREG(in_sb.st_mode)) {
        close(in_fd);
        return EXIT_STAT_IN;
    }
    if (in_sb.st_size < (off_t)sizeof(CdsInputHeader)) {
        close(in_fd);
        return EXIT_BAD_SIZE;
    }
    size_t in_size = (size_t)in_sb.st_size;
    if (in_size > (512ULL << 20)) {
        close(in_fd);
        return EXIT_BAD_SIZE;
    }

    int out_fd = open(out_path, O_WRONLY | O_CREAT, 0644);
    if (out_fd < 0) {
        close(in_fd);
        return EXIT_OPEN_OUT;
    }
    st->out_fd = out_fd;

    struct stat out_sb;
    if (fstat(out_fd, &out_sb) != 0) {
        close(out_fd);
        close(in_fd);
        return EXIT_OPEN_OUT;
    }
    if (out_sb.st_dev == in_sb.st_dev && out_sb.st_ino == in_sb.st_ino) {
        close(out_fd);
        close(in_fd);
        return EXIT_ALIAS;
    }

    size_t map_len = (in_size + 16383ULL) & ~16383ULL;
    uint8_t *buf = (uint8_t *)mmap(NULL, map_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (buf == MAP_FAILED) {
        close(out_fd);
        close(in_fd);
        return EXIT_MMAP;
    }

    size_t got = 0;
    while (got < in_size) {
        ssize_t r = read(in_fd, buf + got, in_size - got);
        if (r < 0) {
            if (errno == EINTR) continue;
            munmap(buf, map_len);
            close(out_fd);
            close(in_fd);
            return EXIT_READ_IN;
        }
        if (r == 0) {
            munmap(buf, map_len);
            close(out_fd);
            close(in_fd);
            return EXIT_READ_IN;
        }
        got += (size_t)r;
    }

    st->in_buf = buf;
    st->in_size = in_size;
    st->in_map_len = map_len;
    memcpy(&st->hdr, buf, sizeof(CdsInputHeader));
    return EXIT_OK;
}

static int cds_validate_input(const CdsIoState *st) {
    const CdsInputHeader *h = &st->hdr;
    if (h->magic != CDS_INPUT_MAGIC || h->version != CDS_ABI_VERSION || h->reserved != 0) {
        return EXIT_BAD_HEADER;
    }
    if (h->flags != FLAG_NORMAL && h->flags != FLAG_MATH_PROBE) {
        return EXIT_BAD_HEADER;
    }
    if (h->n_curves == 0 || h->n_curves > MAX_CURVES) {
        return EXIT_BAD_DOMAIN;
    }

    if (h->flags == FLAG_MATH_PROBE) {
        if (h->n_intervals != 0 || h->n_pillars != 0 || h->target_pillar != 0) {
            return EXIT_BAD_HEADER;
        }
        size_t expected = sizeof(CdsInputHeader) + 2ULL * h->n_curves * sizeof(double);
        if (st->in_size != expected) {
            return EXIT_BAD_SIZE;
        }
        const double *vals = (const double *)(st->in_buf + sizeof(CdsInputHeader));
        for (uint64_t i = 0; i < 2ULL * h->n_curves; i++) {
            if (!is_finite_f64(vals[i])) return EXIT_NONFINITE_IN;
        }
        const double *ln_in = vals + h->n_curves;
        for (uint64_t i = 0; i < h->n_curves; i++) {
            if (!(ln_in[i] > 0.0)) return EXIT_BAD_DOMAIN;
        }
        return EXIT_OK;
    }

    if (h->n_intervals == 0 || h->n_intervals > MAX_INTERVALS ||
        h->n_pillars == 0 || h->n_pillars > MAX_PILLARS ||
        h->target_pillar >= h->n_pillars) {
        return EXIT_BAD_DOMAIN;
    }

    uint64_t N = h->n_curves;
    uint64_t K = h->n_intervals;
    uint64_t M = h->n_pillars;
    size_t sched_bytes = (4ULL * K + M) * 8ULL;
    size_t arrays_bytes = (K + M + 3ULL) * N * 8ULL;
    if (st->in_size != sizeof(CdsInputHeader) + sched_bytes + arrays_bytes) {
        return EXIT_BAD_SIZE;
    }

    const uint8_t *p = st->in_buf + sizeof(CdsInputHeader);
    const double *dt = (const double *)p; p += K * 8;
    const double *acc = (const double *)p; p += K * 8;
    const double *pdt = (const double *)p; p += K * 8;
    const double *ee = (const double *)p; p += K * 8;
    const uint64_t *pend = (const uint64_t *)p; p += M * 8;
    const double *r_fwd = (const double *)p; p += K * N * 8;
    const double *spreads = (const double *)p; p += M * N * 8;
    const double *rec = (const double *)p; p += N * 8;
    const double *cpn = (const double *)p; p += N * 8;
    const double *notl = (const double *)p;

    for (uint64_t j = 0; j < K; j++) {
        if (!is_finite_f64(dt[j]) || !is_finite_f64(acc[j]) ||
            !is_finite_f64(pdt[j]) || !is_finite_f64(ee[j])) {
            return EXIT_NONFINITE_IN;
        }
        if (!(dt[j] > 0.0) || acc[j] < 0.0 || pdt[j] < 0.0 || ee[j] < 0.0) {
            return EXIT_BAD_DOMAIN;
        }
    }
    uint64_t prev_end = 0;
    for (uint64_t k = 0; k < M; k++) {
        if (pend[k] <= prev_end || pend[k] > K) return EXIT_BAD_DOMAIN;
        prev_end = pend[k];
    }
    if (prev_end != K) return EXIT_BAD_DOMAIN;

    for (uint64_t idx = 0; idx < K * N; idx++) {
        if (!is_finite_f64(r_fwd[idx])) return EXIT_NONFINITE_IN;
        if (r_fwd[idx] < MIN_RATE || r_fwd[idx] > MAX_RATE) return EXIT_BAD_DOMAIN;
    }
    for (uint64_t idx = 0; idx < M * N; idx++) {
        if (!is_finite_f64(spreads[idx])) return EXIT_NONFINITE_IN;
        if (spreads[idx] < MIN_SPREAD || spreads[idx] > MAX_SPREAD) return EXIT_BAD_DOMAIN;
    }
    for (uint64_t i = 0; i < N; i++) {
        if (!is_finite_f64(rec[i]) || !is_finite_f64(cpn[i]) || !is_finite_f64(notl[i])) {
            return EXIT_NONFINITE_IN;
        }
        if (rec[i] < 0.0 || rec[i] > MAX_RECOVERY) return EXIT_BAD_DOMAIN;
        if (cpn[i] < 0.0 || cpn[i] > MAX_COUPON) return EXIT_BAD_DOMAIN;
        if (!(notl[i] > 0.0)) return EXIT_BAD_DOMAIN;
    }
    return EXIT_OK;
}

static int cds_io_write_and_close(CdsIoState *st, const void *out_buf, size_t out_size, uint64_t n_doubles) {
    /* Hardening Rule #3: Post-compute output finiteness guard */
    const double *vals = (const double *)((const uint8_t *)out_buf + sizeof(CdsOutputHeader));
    for (uint64_t i = 0; i < n_doubles; i++) {
        if (!is_finite_f64(vals[i])) {
            munmap(st->in_buf, st->in_map_len);
            close(st->out_fd);
            close(st->in_fd);
            return EXIT_NONFINITE_OUT;
        }
    }

    /* Hardening Rule #1: ftruncate ONLY AFTER aliasing check passed and compute succeeded */
    if (ftruncate(st->out_fd, 0) != 0) {
        munmap(st->in_buf, st->in_map_len);
        close(st->out_fd);
        close(st->in_fd);
        return EXIT_WRITE_OUT;
    }

    const uint8_t *p = (const uint8_t *)out_buf;
    size_t left = out_size;
    while (left > 0) {
        ssize_t w = write(st->out_fd, p, left);
        if (w < 0) {
            if (errno == EINTR) continue;
            munmap(st->in_buf, st->in_map_len);
            close(st->out_fd);
            close(st->in_fd);
            return EXIT_WRITE_OUT;
        }
        if (w == 0) {
            munmap(st->in_buf, st->in_map_len);
            close(st->out_fd);
            close(st->in_fd);
            return EXIT_WRITE_OUT;
        }
        p += (size_t)w;
        left -= (size_t)w;
    }

    munmap(st->in_buf, st->in_map_len);
    int rc_out = close(st->out_fd);
    int rc_in = close(st->in_fd);
    if (rc_out != 0 || rc_in != 0) return EXIT_CLOSE;
    return EXIT_OK;
}

#endif /* CDS_COMMON_H */
