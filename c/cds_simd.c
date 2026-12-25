/* 100% matched 4-wide NEON-C baseline (<arm_neon.h>, 2x float64x2_t dual-bank
 * vectorization, exact same degree-7/6/4 Estrin Taylor kernels, all-big |u| >= 0.05
 * skip-Taylor branch, acc[j] == 0 fast branch, dedicated lam=0 / lam=MAX kernels,
 * value-only CVA phi1 kernel, inline Cody-Waite exp_4d/ln_2d with natural IEEE-754
 * +Inf overflow, and identical CNTVCT_EL0 timer boundaries).
 * Compiled with: clang -O3 -mcpu=native
 */

#include <arm_neon.h>
#include "cds_common.h"

typedef struct {
    float64x2_t a;
    float64x2_t b;
} f64x4_t;

static inline float64x2_t neon_exp_2d(float64x2_t x) {
    const float64x2_t c_lo = vdupq_n_f64(-746.0);
    const float64x2_t c_hi = vdupq_n_f64(711.0);
    const float64x2_t inv_ln2 = vdupq_n_f64(1.44269504088896340736);
    const float64x2_t ln2_hi = vdupq_n_f64(0.69314718055966295651160180568695068359375);
    const float64x2_t ln2_lo = vdupq_n_f64(2.8235290563031577122588448175013436025525412068e-13);

    /* Clamp to [-746, +711]: prevents exponent wrap while preserving natural +Inf overflow for x > ln(DBL_MAX) */
    float64x2_t xc = vmaxq_f64(vminq_f64(x, c_hi), c_lo);

    float64x2_t kf = vrndnq_f64(vmulq_f64(xc, inv_ln2));
    int64x2_t k = vcvtnq_s64_f64(kf);

    float64x2_t r = vfmsq_f64(xc, kf, ln2_hi);
    r = vfmsq_f64(r, kf, ln2_lo);

    /* Degree-13 Estrin polynomial for exp(r) on |r| <= 0.3466 (<= 1.0 ULP) */
    float64x2_t r2 = vmulq_f64(r, r);
    float64x2_t r4 = vmulq_f64(r2, r2);

    float64x2_t pCD = vfmaq_f64(vdupq_n_f64(1.0 / 479001600.0), r, vdupq_n_f64(1.0 / 6227020800.0));
    float64x2_t pAB = vfmaq_f64(vdupq_n_f64(1.0 / 3628800.0), r, vdupq_n_f64(1.0 / 39916800.0));
    float64x2_t p89 = vfmaq_f64(vdupq_n_f64(1.0 / 40320.0), r, vdupq_n_f64(1.0 / 362880.0));
    float64x2_t w1 = vfmaq_f64(vfmaq_f64(p89, r2, pAB), r4, pCD);

    float64x2_t p67 = vfmaq_f64(vdupq_n_f64(1.0 / 720.0), r, vdupq_n_f64(1.0 / 5040.0));
    float64x2_t p45 = vfmaq_f64(vdupq_n_f64(1.0 / 24.0), r, vdupq_n_f64(1.0 / 120.0));
    float64x2_t q1 = vfmaq_f64(vfmaq_f64(p45, r2, p67), r4, w1);

    float64x2_t p23 = vfmaq_f64(vdupq_n_f64(1.0 / 2.0), r, vdupq_n_f64(1.0 / 6.0));
    float64x2_t tail = vfmaq_f64(vmulq_f64(r2, p23), r4, q1);
    float64x2_t poly = vaddq_f64(vaddq_f64(vdupq_n_f64(1.0), r), tail);

    /* Split-k scaling: k1 = k >> 1, k2 = k - k1 -> both normal IEEE-754 exponents */
    int64x2_t k1 = vshrq_n_s64(k, 1);
    int64x2_t k2 = vsubq_s64(k, k1);
    int64x2_t bias = vdupq_n_s64(1023);
    float64x2_t s1 = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(k1, bias), 52));
    float64x2_t s2 = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(k2, bias), 52));
    return vmulq_f64(vmulq_f64(poly, s1), s2);
}

static inline f64x4_t neon_exp_4d(f64x4_t x) {
    f64x4_t y;
    y.a = neon_exp_2d(x.a);
    y.b = neon_exp_2d(x.b);
    return y;
}

static inline float64x2_t neon_ln_2d(float64x2_t x) {
    /* Branchless 2^54 subnormal-safe normalization (handles 5e-324 .. 1.797e308, <= 2.0 ULP) */
    const float64x2_t min_norm = vreinterpretq_f64_u64(vdupq_n_u64(0x0010000000000000ULL));
    const float64x2_t two54 = vdupq_n_f64(18014398509481984.0);
    const float64x2_t one = vdupq_n_f64(1.0);
    const float64x2_t half = vdupq_n_f64(0.5);
    const float64x2_t sqrt2 = vdupq_n_f64(1.41421356237309504880);
    const float64x2_t ln2_hi = vdupq_n_f64(0.69314718055966295651160180568695068359375);
    const float64x2_t ln2_lo = vdupq_n_f64(2.8235290563031577122588448175013436025525412068e-13);

    uint64x2_t is_sub = vcltq_f64(x, min_norm);
    float64x2_t xs = vmulq_f64(x, vbslq_f64(is_sub, two54, one));
    int64x2_t bias = vbslq_s64(is_sub, vdupq_n_s64(1077), vdupq_n_s64(1023));

    uint64x2_t u = vreinterpretq_u64_f64(xs);
    int64x2_t e_int = vsubq_s64(vreinterpretq_s64_u64(vshrq_n_u64(u, 52)), bias);
    uint64x2_t m_bits = vorrq_u64(vandq_u64(u, vdupq_n_u64(0x000FFFFFFFFFFFFFULL)),
                                  vdupq_n_u64(0x3FF0000000000000ULL));
    float64x2_t m = vreinterpretq_f64_u64(m_bits);

    uint64x2_t ge = vcgeq_f64(m, sqrt2);
    m = vbslq_f64(ge, vmulq_f64(m, half), m);
    e_int = vsubq_s64(e_int, vreinterpretq_s64_u64(ge));

    float64x2_t f = vsubq_f64(m, one);
    float64x2_t t = vdivq_f64(f, vaddq_f64(m, one));
    float64x2_t s = vmulq_f64(t, t);
    float64x2_t s2 = vmulq_f64(s, s);
    float64x2_t s4 = vmulq_f64(s2, s2);
    float64x2_t s8 = vmulq_f64(s4, s4);

    /* ln(m) = 2*t + (2*t*s) * (1/3 + s/5 + s^2/7 + ... + s^8/19) */
    float64x2_t c12 = vfmaq_f64(vdupq_n_f64(1.0 / 3.0), s, vdupq_n_f64(1.0 / 5.0));
    float64x2_t c34 = vfmaq_f64(vdupq_n_f64(1.0 / 7.0), s, vdupq_n_f64(1.0 / 9.0));
    float64x2_t c56 = vfmaq_f64(vdupq_n_f64(1.0 / 11.0), s, vdupq_n_f64(1.0 / 13.0));
    float64x2_t c78 = vfmaq_f64(vdupq_n_f64(1.0 / 15.0), s, vdupq_n_f64(1.0 / 17.0));

    float64x2_t p0 = vfmaq_f64(c12, s2, c34);
    float64x2_t p1 = vfmaq_f64(c56, s2, c78);
    float64x2_t q = vfmaq_f64(vfmaq_f64(p0, s4, p1), s8, vdupq_n_f64(1.0 / 19.0));
    float64x2_t t2 = vaddq_f64(t, t);
    float64x2_t ln_m = vfmaq_f64(t2, vmulq_f64(t2, s), q);

    float64x2_t ef = vcvtq_f64_s64(e_int);
    return vfmaq_f64(vfmaq_f64(ln_m, ef, ln2_lo), ef, ln2_hi);
}

/* Exact matched Estrin Taylor degrees: phi1 deg 7, psi deg 6, chi deg 4 */
static inline float64x2_t estrin7_phi1(float64x2_t u, float64x2_t u2, float64x2_t u4) {
    float64x2_t top = vfmaq_f64(
        vfmaq_f64(vdupq_n_f64(1.0 / 120.0), u, vdupq_n_f64(-1.0 / 720.0)),
        u2,
        vfmaq_f64(vdupq_n_f64(1.0 / 5040.0), u, vdupq_n_f64(-1.0 / 40320.0)));
    float64x2_t mid = vfmaq_f64(vdupq_n_f64(1.0 / 6.0), u, vdupq_n_f64(-1.0 / 24.0));
    float64x2_t low = vfmaq_f64(vdupq_n_f64(1.0), u, vdupq_n_f64(-1.0 / 2.0));
    return vfmaq_f64(vfmaq_f64(low, u2, mid), u4, top);
}

static inline float64x2_t estrin6_psi(float64x2_t u, float64x2_t u2, float64x2_t u4) {
    float64x2_t top = vfmaq_f64(
        vfmaq_f64(vdupq_n_f64(1.0 / 144.0), u, vdupq_n_f64(-1.0 / 840.0)),
        u2, vdupq_n_f64(1.0 / 5760.0));
    float64x2_t mid = vfmaq_f64(vdupq_n_f64(1.0 / 8.0), u, vdupq_n_f64(-1.0 / 30.0));
    float64x2_t low = vfmaq_f64(vdupq_n_f64(1.0 / 2.0), u, vdupq_n_f64(-1.0 / 3.0));
    return vfmaq_f64(vfmaq_f64(low, u2, mid), u4, top);
}

static inline float64x2_t estrin4_chi(float64x2_t u, float64x2_t u2) {
    float64x2_t mid = vfmaq_f64(
        vfmaq_f64(vdupq_n_f64(1.0 / 10.0), u, vdupq_n_f64(-1.0 / 36.0)),
        u2, vdupq_n_f64(1.0 / 168.0));
    float64x2_t low = vfmaq_f64(vdupq_n_f64(1.0 / 3.0), u, vdupq_n_f64(-1.0 / 4.0));
    return vfmaq_f64(low, u2, mid);
}

static inline float64x2_t estrin7_psi(float64x2_t u, float64x2_t u2, float64x2_t u4) {
    float64x2_t top = vfmaq_f64(
        vfmaq_f64(vdupq_n_f64(1.0 / 144.0), u, vdupq_n_f64(-1.0 / 840.0)),
        u2,
        vfmaq_f64(vdupq_n_f64(1.0 / 5760.0), u, vdupq_n_f64(-1.0 / 45360.0)));
    float64x2_t mid = vfmaq_f64(vdupq_n_f64(1.0 / 8.0), u, vdupq_n_f64(-1.0 / 30.0));
    float64x2_t low = vfmaq_f64(vdupq_n_f64(1.0 / 2.0), u, vdupq_n_f64(-1.0 / 3.0));
    return vfmaq_f64(vfmaq_f64(low, u2, mid), u4, top);
}

static inline float64x2_t estrin7_chi(float64x2_t u, float64x2_t u2, float64x2_t u4) {
    float64x2_t top = vfmaq_f64(
        vfmaq_f64(vdupq_n_f64(1.0 / 168.0), u, vdupq_n_f64(-1.0 / 960.0)),
        u2,
        vfmaq_f64(vdupq_n_f64(1.0 / 6480.0), u, vdupq_n_f64(-1.0 / 50400.0)));
    float64x2_t mid = vfmaq_f64(vdupq_n_f64(1.0 / 10.0), u, vdupq_n_f64(-1.0 / 36.0));
    float64x2_t low = vfmaq_f64(vdupq_n_f64(1.0 / 3.0), u, vdupq_n_f64(-1.0 / 4.0));
    return vfmaq_f64(vfmaq_f64(low, u2, mid), u4, top);
}

static __attribute__((noinline)) void phi_psi_chi_slow_4d(
    f64x4_t u, float64x2_t au_a, float64x2_t au_b,
    f64x4_t *restrict e_out, f64x4_t *restrict phi1_out, f64x4_t *restrict psi_out, f64x4_t *restrict chi_out
) {
    const float64x2_t one = vdupq_n_f64(1.0);
    double min_au = vminvq_f64(vminq_f64(au_a, au_b));
    if (min_au >= TAYLOR_THRESH) {
        /* All 4 lanes >= 0.05: skip Taylor completely */
        f64x4_t nu = { vnegq_f64(u.a), vnegq_f64(u.b) };
        f64x4_t ec = neon_exp_4d(nu);
        float64x2_t inv_a = vdivq_f64(one, u.a), inv_b = vdivq_f64(one, u.b);
        float64x2_t p1_a = vmulq_f64(vsubq_f64(one, ec.a), inv_a);
        float64x2_t p1_b = vmulq_f64(vsubq_f64(one, ec.b), inv_b);
        float64x2_t ps_a = vmulq_f64(vsubq_f64(p1_a, ec.a), inv_a);
        float64x2_t ps_b = vmulq_f64(vsubq_f64(p1_b, ec.b), inv_b);
        float64x2_t ch_a = vmulq_f64(vsubq_f64(vaddq_f64(ps_a, ps_a), ec.a), inv_a);
        float64x2_t ch_b = vmulq_f64(vsubq_f64(vaddq_f64(ps_b, ps_b), ec.b), inv_b);
        *e_out = ec;
        phi1_out->a = p1_a; phi1_out->b = p1_b;
        psi_out->a = ps_a;  psi_out->b = ps_b;
        chi_out->a = ch_a;  chi_out->b = ch_b;
        return;
    }

    /* Mixed batch: compute both and blend per-lane */
    const float64x2_t v_thr = vdupq_n_f64(TAYLOR_THRESH);
    uint64x2_t sm_a = vcltq_f64(au_a, v_thr);
    uint64x2_t sm_b = vcltq_f64(au_b, v_thr);

    float64x2_t u2_a = vmulq_f64(u.a, u.a), u2_b = vmulq_f64(u.b, u.b);
    float64x2_t u4_a = vmulq_f64(u2_a, u2_a), u4_b = vmulq_f64(u2_b, u2_b);
    float64x2_t p1t_a = estrin7_phi1(u.a, u2_a, u4_a), p1t_b = estrin7_phi1(u.b, u2_b, u4_b);
    float64x2_t pst_a = estrin7_psi(u.a, u2_a, u4_a),  pst_b = estrin7_psi(u.b, u2_b, u4_b);
    float64x2_t cht_a = estrin7_chi(u.a, u2_a, u4_a),  cht_b = estrin7_chi(u.b, u2_b, u4_b);
    float64x2_t et_a = vfmsq_f64(one, u.a, p1t_a),     et_b = vfmsq_f64(one, u.b, p1t_b);

    f64x4_t nu = { vnegq_f64(u.a), vnegq_f64(u.b) };
    f64x4_t ec = neon_exp_4d(nu);
    float64x2_t su_a = vbslq_f64(sm_a, one, u.a), su_b = vbslq_f64(sm_b, one, u.b);
    float64x2_t inv_a = vdivq_f64(one, su_a),     inv_b = vdivq_f64(one, su_b);
    float64x2_t p1c_a = vmulq_f64(vsubq_f64(one, ec.a), inv_a);
    float64x2_t p1c_b = vmulq_f64(vsubq_f64(one, ec.b), inv_b);
    float64x2_t psc_a = vmulq_f64(vsubq_f64(p1c_a, ec.a), inv_a);
    float64x2_t psc_b = vmulq_f64(vsubq_f64(p1c_b, ec.b), inv_b);
    float64x2_t chc_a = vmulq_f64(vsubq_f64(vaddq_f64(psc_a, psc_a), ec.a), inv_a);
    float64x2_t chc_b = vmulq_f64(vsubq_f64(vaddq_f64(psc_b, psc_b), ec.b), inv_b);

    e_out->a    = vbslq_f64(sm_a, et_a, ec.a);     e_out->b    = vbslq_f64(sm_b, et_b, ec.b);
    phi1_out->a = vbslq_f64(sm_a, p1t_a, p1c_a);   phi1_out->b = vbslq_f64(sm_b, p1t_b, p1c_b);
    psi_out->a  = vbslq_f64(sm_a, pst_a, psc_a);   psi_out->b  = vbslq_f64(sm_b, pst_b, psc_b);
    chi_out->a  = vbslq_f64(sm_a, cht_a, chc_a);   chi_out->b  = vbslq_f64(sm_b, cht_b, chc_b);
}

static inline void phi_psi_chi_4d(
    f64x4_t u,
    f64x4_t *restrict e_out, f64x4_t *restrict phi1_out, f64x4_t *restrict psi_out, f64x4_t *restrict chi_out
) {
    const float64x2_t one = vdupq_n_f64(1.0);
    float64x2_t au_a = vabsq_f64(u.a);
    float64x2_t au_b = vabsq_f64(u.b);
    double max_au = vmaxvq_f64(vmaxq_f64(au_a, au_b));

    if (__builtin_expect(max_au < TAYLOR_THRESH, 1)) {
        float64x2_t u2_a = vmulq_f64(u.a, u.a), u2_b = vmulq_f64(u.b, u.b);
        float64x2_t u4_a = vmulq_f64(u2_a, u2_a), u4_b = vmulq_f64(u2_b, u2_b);
        phi1_out->a = estrin7_phi1(u.a, u2_a, u4_a);
        phi1_out->b = estrin7_phi1(u.b, u2_b, u4_b);
        psi_out->a  = estrin6_psi(u.a, u2_a, u4_a);
        psi_out->b  = estrin6_psi(u.b, u2_b, u4_b);
        chi_out->a  = estrin4_chi(u.a, u2_a);
        chi_out->b  = estrin4_chi(u.b, u2_b);
        e_out->a    = vfmsq_f64(one, u.a, phi1_out->a);
        e_out->b    = vfmsq_f64(one, u.b, phi1_out->b);
        return;
    }

    phi_psi_chi_slow_4d(u, au_a, au_b, e_out, phi1_out, psi_out, chi_out);
}

/* Dedicated lam == 0 discount-only RPV01 kernel (matches _eval_pillar_f0_4d) */
static inline f64x4_t eval_pillar_f0_4d(
    const double *restrict dt_arr, const double *restrict pdt_arr,
    const f64x4_t *restrict r_vec, uint64_t j0, uint64_t j1, f64x4_t p_start
) {
    const float64x2_t one = vdupq_n_f64(1.0);
    f64x4_t p = p_start;
    f64x4_t rpv = { vdupq_n_f64(0.0), vdupq_n_f64(0.0) };

    for (uint64_t j = j0; j < j1; j++) {
        float64x2_t dt = vdupq_n_f64(dt_arr[j]);
        float64x2_t pdt = vdupq_n_f64(pdt_arr[j]);
        f64x4_t u = { vmulq_f64(r_vec[j].a, dt), vmulq_f64(r_vec[j].b, dt) };
        double max_au = vmaxvq_f64(vmaxq_f64(vabsq_f64(u.a), vabsq_f64(u.b)));
        f64x4_t e;
        if (__builtin_expect(max_au < TAYLOR_THRESH, 1)) {
            float64x2_t u2_a = vmulq_f64(u.a, u.a), u2_b = vmulq_f64(u.b, u.b);
            float64x2_t u4_a = vmulq_f64(u2_a, u2_a), u4_b = vmulq_f64(u2_b, u2_b);
            e.a = vfmsq_f64(one, u.a, estrin7_phi1(u.a, u2_a, u4_a));
            e.b = vfmsq_f64(one, u.b, estrin7_phi1(u.b, u2_b, u4_b));
        } else {
            f64x4_t nu = { vnegq_f64(u.a), vnegq_f64(u.b) };
            e = neon_exp_4d(nu);
        }
        p.a = vmulq_f64(p.a, e.a);
        p.b = vmulq_f64(p.b, e.b);
        rpv.a = vfmaq_f64(rpv.a, pdt, p.a);
        rpv.b = vfmaq_f64(rpv.b, pdt, p.b);
    }
    return rpv;
}

/* Dedicated value-only prot & rpv kernel for lam == MAX_HAZARD (matches _eval_pillar_val_4d) */
static inline void eval_pillar_val_4d(
    const double *restrict dt_arr, const double *restrict acc_arr, const double *restrict pdt_arr,
    const f64x4_t *restrict r_vec, uint64_t j0, uint64_t j1,
    f64x4_t p_start, f64x4_t lam, f64x4_t *restrict prot_o, f64x4_t *restrict rpv_o
) {
    const float64x2_t one = vdupq_n_f64(1.0);
    f64x4_t p = p_start;
    f64x4_t prot = { vdupq_n_f64(0.0), vdupq_n_f64(0.0) };
    f64x4_t rpv = { vdupq_n_f64(0.0), vdupq_n_f64(0.0) };

    for (uint64_t j = j0; j < j1; j++) {
        float64x2_t dt = vdupq_n_f64(dt_arr[j]);
        float64x2_t pdt = vdupq_n_f64(pdt_arr[j]);
        float64x2_t acc = vdupq_n_f64(acc_arr[j]);
        f64x4_t u = {
            vmulq_f64(vaddq_f64(r_vec[j].a, lam.a), dt),
            vmulq_f64(vaddq_f64(r_vec[j].b, lam.b), dt),
        };
        double min_au = vminvq_f64(vminq_f64(vabsq_f64(u.a), vabsq_f64(u.b)));
        f64x4_t e, phi1, psi;
        if (__builtin_expect(min_au >= TAYLOR_THRESH, 1)) {
            f64x4_t nu = { vnegq_f64(u.a), vnegq_f64(u.b) };
            e = neon_exp_4d(nu);
            float64x2_t inv_a = vdivq_f64(one, u.a), inv_b = vdivq_f64(one, u.b);
            phi1.a = vmulq_f64(vsubq_f64(one, e.a), inv_a);
            phi1.b = vmulq_f64(vsubq_f64(one, e.b), inv_b);
            psi.a  = vmulq_f64(vsubq_f64(phi1.a, e.a), inv_a);
            psi.b  = vmulq_f64(vsubq_f64(phi1.b, e.b), inv_b);
        } else {
            float64x2_t u2_a = vmulq_f64(u.a, u.a), u2_b = vmulq_f64(u.b, u.b);
            float64x2_t u4_a = vmulq_f64(u2_a, u2_a), u4_b = vmulq_f64(u2_b, u2_b);
            phi1.a = estrin7_phi1(u.a, u2_a, u4_a);
            phi1.b = estrin7_phi1(u.b, u2_b, u4_b);
            psi.a  = estrin6_psi(u.a, u2_a, u4_a);
            psi.b  = estrin6_psi(u.b, u2_b, u4_b);
            e.a    = vfmsq_f64(one, u.a, phi1.a);
            e.b    = vfmsq_f64(one, u.b, phi1.b);
        }

        float64x2_t dtp_a = vmulq_f64(dt, p.a), dtp_b = vmulq_f64(dt, p.b);
        p.a = vmulq_f64(p.a, e.a);
        p.b = vmulq_f64(p.b, e.b);
        float64x2_t ldp_a = vmulq_f64(lam.a, dtp_a), ldp_b = vmulq_f64(lam.b, dtp_b);
        prot.a = vfmaq_f64(prot.a, ldp_a, phi1.a);
        prot.b = vfmaq_f64(prot.b, ldp_b, phi1.b);
        rpv.a  = vfmaq_f64(rpv.a, pdt, p.a);
        rpv.b  = vfmaq_f64(rpv.b, pdt, p.b);
        rpv.a  = vfmaq_f64(rpv.a, ldp_a, vfmaq_f64(vmulq_f64(acc, phi1.a), dt, psi.a));
        rpv.b  = vfmaq_f64(rpv.b, ldp_b, vfmaq_f64(vmulq_f64(acc, phi1.b), dt, psi.b));
    }
    *prot_o = prot;
    *rpv_o = rpv;
}

static inline void eval_pillar_4d(
    const double *restrict dt_arr, const double *restrict acc_arr, const double *restrict pdt_arr,
    const f64x4_t *restrict r_vec, uint64_t j0, uint64_t j1,
    f64x4_t p_start, f64x4_t lam,
    f64x4_t *restrict prot_o, f64x4_t *restrict dprot_o, f64x4_t *restrict rpv_o,
    f64x4_t *restrict drpv_o, f64x4_t *restrict pend_o
) {
    f64x4_t p = p_start;
    float64x2_t tau = vdupq_n_f64(0.0);
    f64x4_t prot = { vdupq_n_f64(0.0), vdupq_n_f64(0.0) };
    f64x4_t dprot = { vdupq_n_f64(0.0), vdupq_n_f64(0.0) };
    f64x4_t rpv = { vdupq_n_f64(0.0), vdupq_n_f64(0.0) };
    f64x4_t drpv = { vdupq_n_f64(0.0), vdupq_n_f64(0.0) };

    for (uint64_t j = j0; j < j1; j++) {
        float64x2_t dt = vdupq_n_f64(dt_arr[j]);
        float64x2_t pdt = vdupq_n_f64(pdt_arr[j]);
        f64x4_t u = {
            vmulq_f64(vaddq_f64(r_vec[j].a, lam.a), dt),
            vmulq_f64(vaddq_f64(r_vec[j].b, lam.b), dt),
        };

        f64x4_t e, phi1, psi, chi;
        phi_psi_chi_4d(u, &e, &phi1, &psi, &chi);

        float64x2_t dtp_a = vmulq_f64(dt, p.a), dtp_b = vmulq_f64(dt, p.b);
        p.a = vmulq_f64(p.a, e.a);
        p.b = vmulq_f64(p.b, e.b);
        float64x2_t ldp_a = vmulq_f64(lam.a, dtp_a), ldp_b = vmulq_f64(lam.b, dtp_b);

        prot.a = vfmaq_f64(prot.a, ldp_a, phi1.a);
        prot.b = vfmaq_f64(prot.b, ldp_b, phi1.b);

        float64x2_t w1_a = vfmsq_f64(dtp_a, ldp_a, tau), w1_b = vfmsq_f64(dtp_b, ldp_b, tau);
        float64x2_t w2_a = vmulq_f64(ldp_a, dt),         w2_b = vmulq_f64(ldp_b, dt);
        float64x2_t tpsi_a = vmulq_f64(w2_a, psi.a),     tpsi_b = vmulq_f64(w2_b, psi.b);

        dprot.a = vsubq_f64(vfmaq_f64(dprot.a, w1_a, phi1.a), tpsi_a);
        dprot.b = vsubq_f64(vfmaq_f64(dprot.b, w1_b, phi1.b), tpsi_b);

        float64x2_t fee_a = vmulq_f64(pdt, p.a), fee_b = vmulq_f64(pdt, p.b);
        tau = vaddq_f64(tau, dt);
        rpv.a  = vaddq_f64(rpv.a, fee_a);
        rpv.b  = vaddq_f64(rpv.b, fee_b);
        drpv.a = vfmsq_f64(drpv.a, tau, fee_a);
        drpv.b = vfmsq_f64(drpv.b, tau, fee_b);

        /* Fast branch on scalar acc[j] == 0.0 (40/41 = 97.6% of IMM intervals, matching ARM64) */
        double acc_s = acc_arr[j];
        if (__builtin_expect(acc_s == 0.0, 1)) {
            rpv.a = vaddq_f64(rpv.a, tpsi_a);
            rpv.b = vaddq_f64(rpv.b, tpsi_b);
            drpv.a = vfmsq_f64(vfmaq_f64(drpv.a, vmulq_f64(w1_a, dt), psi.a), vmulq_f64(w2_a, dt), chi.a);
            drpv.b = vfmsq_f64(vfmaq_f64(drpv.b, vmulq_f64(w1_b, dt), psi.b), vmulq_f64(w2_b, dt), chi.b);
        } else {
            float64x2_t acc = vdupq_n_f64(acc_s);
            float64x2_t apdp_a = vfmaq_f64(vmulq_f64(acc, phi1.a), dt, psi.a);
            float64x2_t apdp_b = vfmaq_f64(vmulq_f64(acc, phi1.b), dt, psi.b);
            float64x2_t apdc_a = vfmaq_f64(vmulq_f64(acc, psi.a), dt, chi.a);
            float64x2_t apdc_b = vfmaq_f64(vmulq_f64(acc, psi.b), dt, chi.b);
            rpv.a  = vfmaq_f64(rpv.a, ldp_a, apdp_a);
            rpv.b  = vfmaq_f64(rpv.b, ldp_b, apdp_b);
            drpv.a = vfmsq_f64(vfmaq_f64(drpv.a, w1_a, apdp_a), w2_a, apdc_a);
            drpv.b = vfmsq_f64(vfmaq_f64(drpv.b, w1_b, apdp_b), w2_b, apdc_b);
        }
    }
    *prot_o = prot;
    *dprot_o = dprot;
    *rpv_o = rpv;
    *drpv_o = drpv;
    *pend_o = p;
}

static int bootstrap_4d(
    const double *restrict dt_arr, const double *restrict acc_arr, const double *restrict pdt_arr,
    const uint64_t *restrict pend_arr, const f64x4_t *restrict r_vec, const f64x4_t *restrict s_vec,
    f64x4_t lgd, uint64_t start_p, uint64_t end_p,
    f64x4_t p_prev, f64x4_t prot_prev, f64x4_t rpv_prev, f64x4_t surv_prev,
    f64x4_t *restrict lam_out, f64x4_t *restrict surv_out, f64x4_t *restrict prot_cum,
    f64x4_t *restrict rpv_cum, f64x4_t *restrict p_cum
) {
    const float64x2_t zero = vdupq_n_f64(0.0);
    const float64x2_t half = vdupq_n_f64(0.5);
    const float64x2_t one = vdupq_n_f64(1.0);
    const float64x2_t v_maxh = vdupq_n_f64(MAX_HAZARD);
    const float64x2_t v_f0_eps = vdupq_n_f64(1e-15);
    const float64x2_t v_tol = vdupq_n_f64(1e-15);
    const float64x2_t v_df_eps = vdupq_n_f64(1e-18);
    const float64x2_t v_lo_init = vdupq_n_f64(1e-8);
    const float64x2_t v_hi_init = vdupq_n_f64(MAX_HAZARD * 0.5);

    for (uint64_t k = start_p; k < end_p; k++) {
        uint64_t j0 = (k == 0) ? 0ULL : pend_arr[k - 1];
        uint64_t j1 = pend_arr[k];
        f64x4_t sk = s_vec[k];

        /* 1. No-arbitrage lower check at lam = 0 */
        f64x4_t r0 = eval_pillar_f0_4d(dt_arr, pdt_arr, r_vec, j0, j1, p_prev);
        float64x2_t f0_a = vfmsq_f64(vmulq_f64(lgd.a, prot_prev.a), sk.a, vaddq_f64(rpv_prev.a, r0.a));
        float64x2_t f0_b = vfmsq_f64(vmulq_f64(lgd.b, prot_prev.b), sk.b, vaddq_f64(rpv_prev.b, r0.b));
        uint64x2_t neg_m = vorrq_u64(vcgtq_f64(f0_a, v_f0_eps), vcgtq_f64(f0_b, v_f0_eps));
        if ((vgetq_lane_u64(neg_m, 0) | vgetq_lane_u64(neg_m, 1)) != 0ULL) {
            return EXIT_NEG_HAZARD;
        }

        /* 2. Upper bracket check at lam = MAX_HAZARD (value-only) */
        f64x4_t ph, rh;
        f64x4_t vmax4 = { v_maxh, v_maxh };
        eval_pillar_val_4d(dt_arr, acc_arr, pdt_arr, r_vec, j0, j1, p_prev, vmax4, &ph, &rh);
        float64x2_t fhi_a = vfmsq_f64(vmulq_f64(lgd.a, vaddq_f64(prot_prev.a, ph.a)), sk.a, vaddq_f64(rpv_prev.a, rh.a));
        float64x2_t fhi_b = vfmsq_f64(vmulq_f64(lgd.b, vaddq_f64(prot_prev.b, ph.b)), sk.b, vaddq_f64(rpv_prev.b, rh.b));
        uint64x2_t hi_bad = vorrq_u64(vcltq_f64(fhi_a, zero), vcltq_f64(fhi_b, zero));
        if ((vgetq_lane_u64(hi_bad, 0) | vgetq_lane_u64(hi_bad, 1)) != 0ULL) {
            return EXIT_NO_CONVERGE;
        }

        /* 3. Safeguarded Newton-Raphson */
        f64x4_t lo = { zero, zero };
        f64x4_t hi = { v_maxh, v_maxh };
        f64x4_t lam = {
            vminq_f64(vmaxq_f64(vdivq_f64(sk.a, lgd.a), v_lo_init), v_hi_init),
            vminq_f64(vmaxq_f64(vdivq_f64(sk.b, lgd.b), v_lo_init), v_hi_init),
        };

        f64x4_t pk = { zero, zero }, dpk = { zero, zero }, rk = { zero, zero }, drk = { zero, zero }, p_end = p_prev;
        int conv = 0;
        for (int it = 0; it < 40; it++) {
            eval_pillar_4d(dt_arr, acc_arr, pdt_arr, r_vec, j0, j1, p_prev, lam, &pk, &dpk, &rk, &drk, &p_end);
            float64x2_t f_a = vfmsq_f64(vmulq_f64(lgd.a, vaddq_f64(prot_prev.a, pk.a)), sk.a, vaddq_f64(rpv_prev.a, rk.a));
            float64x2_t f_b = vfmsq_f64(vmulq_f64(lgd.b, vaddq_f64(prot_prev.b, pk.b)), sk.b, vaddq_f64(rpv_prev.b, rk.b));
            float64x2_t df_a = vfmsq_f64(vmulq_f64(lgd.a, dpk.a), sk.a, drk.a);
            float64x2_t df_b = vfmsq_f64(vmulq_f64(lgd.b, dpk.b), sk.b, drk.b);

            uint64x2_t fn_a = vcltq_f64(f_a, zero), fn_b = vcltq_f64(f_b, zero);
            lo.a = vbslq_f64(fn_a, lam.a, lo.a); hi.a = vbslq_f64(fn_a, hi.a, lam.a);
            lo.b = vbslq_f64(fn_b, lam.b, lo.b); hi.b = vbslq_f64(fn_b, hi.b, lam.b);

            uint64x2_t done_a = vorrq_u64(vcltq_f64(vabsq_f64(f_a), v_tol), vcltq_f64(vsubq_f64(hi.a, lo.a), v_tol));
            uint64x2_t done_b = vorrq_u64(vcltq_f64(vabsq_f64(f_b), v_tol), vcltq_f64(vsubq_f64(hi.b, lo.b), v_tol));
            uint64x2_t done_all = vandq_u64(done_a, done_b);
            if ((vgetq_lane_u64(done_all, 0) & vgetq_lane_u64(done_all, 1)) != 0ULL) {
                conv = 1;
                break;
            }

            float64x2_t mid_a = vmulq_f64(half, vaddq_f64(lo.a, hi.a));
            float64x2_t mid_b = vmulq_f64(half, vaddq_f64(lo.b, hi.b));
            uint64x2_t dfok_a = vcgtq_f64(df_a, v_df_eps), dfok_b = vcgtq_f64(df_b, v_df_eps);
            float64x2_t cand_a = vsubq_f64(lam.a, vdivq_f64(f_a, vbslq_f64(dfok_a, df_a, one)));
            float64x2_t cand_b = vsubq_f64(lam.b, vdivq_f64(f_b, vbslq_f64(dfok_b, df_b, one)));
            uint64x2_t usen_a = vandq_u64(dfok_a, vandq_u64(vcgtq_f64(cand_a, lo.a), vcltq_f64(cand_a, hi.a)));
            uint64x2_t usen_b = vandq_u64(dfok_b, vandq_u64(vcgtq_f64(cand_b, lo.b), vcltq_f64(cand_b, hi.b)));
            lam.a = vbslq_f64(done_a, lam.a, vbslq_f64(usen_a, cand_a, mid_a));
            lam.b = vbslq_f64(done_b, lam.b, vbslq_f64(usen_b, cand_b, mid_b));
        }
        if (!conv) {
            eval_pillar_4d(dt_arr, acc_arr, pdt_arr, r_vec, j0, j1, p_prev, lam, &pk, &dpk, &rk, &drk, &p_end);
            float64x2_t f_a = vfmsq_f64(vmulq_f64(lgd.a, vaddq_f64(prot_prev.a, pk.a)), sk.a, vaddq_f64(rpv_prev.a, rk.a));
            float64x2_t f_b = vfmsq_f64(vmulq_f64(lgd.b, vaddq_f64(prot_prev.b, pk.b)), sk.b, vaddq_f64(rpv_prev.b, rk.b));
            float64x2_t v_fb = vdupq_n_f64(1e-12);
            uint64x2_t bad = vorrq_u64(vcgtq_f64(vabsq_f64(f_a), v_fb), vcgtq_f64(vabsq_f64(f_b), v_fb));
            if ((vgetq_lane_u64(bad, 0) | vgetq_lane_u64(bad, 1)) != 0ULL) {
                return EXIT_NO_CONVERGE;
            }
        }

        double dt_p = 0.0;
        for (uint64_t j = j0; j < j1; j++) dt_p += dt_arr[j];
        float64x2_t mdt = vdupq_n_f64(-dt_p);
        f64x4_t es = neon_exp_4d((f64x4_t){ vmulq_f64(lam.a, mdt), vmulq_f64(lam.b, mdt) });
        surv_prev.a = vmulq_f64(surv_prev.a, es.a);
        surv_prev.b = vmulq_f64(surv_prev.b, es.b);
        prot_prev.a = vaddq_f64(prot_prev.a, pk.a);
        prot_prev.b = vaddq_f64(prot_prev.b, pk.b);
        rpv_prev.a  = vaddq_f64(rpv_prev.a, rk.a);
        rpv_prev.b  = vaddq_f64(rpv_prev.b, rk.b);
        p_prev = p_end;

        if (lam_out) lam_out[k] = lam;
        if (surv_out) surv_out[k] = surv_prev;
        prot_cum[k] = prot_prev;
        rpv_cum[k] = rpv_prev;
        p_cum[k] = p_prev;
    }
    return EXIT_OK;
}

static inline f64x4_t load4(const double *arr, uint64_t i, uint64_t N) {
    if (i + 3 < N) {
        return (f64x4_t){ vld1q_f64(arr + i), vld1q_f64(arr + i + 2) };
    }
    double tmp[4] = { arr[i], arr[i], arr[i], arr[i] };
    uint64_t rem = N - i;
    for (uint64_t q = 1; q < rem; q++) tmp[q] = arr[i + q];
    return (f64x4_t){ vld1q_f64(tmp), vld1q_f64(tmp + 2) };
}

static inline void store4(double *arr, uint64_t i, uint64_t N, f64x4_t v) {
    if (i + 3 < N) {
        vst1q_f64(arr + i, v.a);
        vst1q_f64(arr + i + 2, v.b);
        return;
    }
    double tmp[4];
    vst1q_f64(tmp, v.a);
    vst1q_f64(tmp + 2, v.b);
    uint64_t rem = N - i;
    for (uint64_t q = 0; q < rem; q++) arr[i + q] = tmp[q];
}

int main(int argc, char **argv) {
    if (argc != 3) return EXIT_USAGE;

    CdsIoState st;
    int rc = cds_io_open_and_load(argv[1], argv[2], &st);
    if (rc != EXIT_OK) return rc;

    rc = cds_validate_input(&st);
    if (rc != EXIT_OK) {
        munmap(st.in_buf, st.in_map_len);
        close(st.out_fd);
        close(st.in_fd);
        return rc;
    }

    uint64_t N = st.hdr.n_curves;
    uint64_t K = st.hdr.n_intervals;
    uint64_t M = st.hdr.n_pillars;
    uint64_t target = st.hdr.target_pillar;
    uint64_t flags = st.hdr.flags;

    uint64_t n_out_doubles = (flags == FLAG_MATH_PROBE) ? (2ULL * N) : ((3ULL * M + 11ULL) * N);
    size_t out_size = sizeof(CdsOutputHeader) + n_out_doubles * sizeof(double);
    size_t out_map_len = (out_size + 16383ULL) & ~16383ULL;
    uint8_t *out_buf = (uint8_t *)mmap(NULL, out_map_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (out_buf == MAP_FAILED) {
        munmap(st.in_buf, st.in_map_len);
        close(st.out_fd);
        close(st.in_fd);
        return EXIT_MMAP;
    }
    pretouch_pages(out_buf, out_size);

    uint64_t freq = read_cntfrq();
    uint64_t t0 = read_cntvct();
    int compute_rc = EXIT_OK;

    if (flags == FLAG_MATH_PROBE) {
        const double *exp_in = (const double *)(st.in_buf + sizeof(CdsInputHeader));
        const double *ln_in = exp_in + N;
        double *exp_out = (double *)(out_buf + sizeof(CdsOutputHeader));
        double *ln_out = exp_out + N;
        for (uint64_t i = 0; i < N; i += 4) {
            f64x4_t xe = load4(exp_in, i, N);
            f64x4_t xl = load4(ln_in, i, N);
            store4(exp_out, i, N, neon_exp_4d(xe));
            store4(ln_out, i, N, (f64x4_t){ neon_ln_2d(xl.a), neon_ln_2d(xl.b) });
        }
    } else {
        const uint8_t *p = st.in_buf + sizeof(CdsInputHeader);
        const double *dt_arr = (const double *)p; p += K * 8;
        const double *acc_arr = (const double *)p; p += K * 8;
        const double *pdt_arr = (const double *)p; p += K * 8;
        const double *ee_arr = (const double *)p; p += K * 8;
        const uint64_t *pend_arr = (const uint64_t *)p; p += M * 8;
        const double *r_fwd = (const double *)p; p += K * N * 8;
        const double *spreads = (const double *)p; p += M * N * 8;
        const double *rec_arr = (const double *)p; p += N * 8;
        const double *cpn_arr = (const double *)p; p += N * 8;
        const double *notl_arr = (const double *)p;

        double *out = (double *)(out_buf + sizeof(CdsOutputHeader));
        double *out_haz = out; out += M * N;
        double *out_surv = out; out += M * N;
        double *out_rpv_t = out; out += N;
        double *out_prot_t = out; out += N;
        double *out_upf_t = out; out += N;
        double *out_cs01 = out; out += N;
        double *out_ir01 = out; out += N;
        double *out_rec01 = out; out += N;
        double *out_jtd = out; out += N;
        double *out_bcs01 = out; out += M * N;
        double *out_cva = out; out += N;
        double *out_resid = out; out += N;
        double *out_upf_10y = out; out += N;
        double *out_rpv_10y = out;

        f64x4_t r_cur[MAX_INTERVALS], r_bump[MAX_INTERVALS];
        f64x4_t s_cur[MAX_PILLARS], s_bump[MAX_PILLARS];
        f64x4_t lam[MAX_PILLARS], surv[MAX_PILLARS];
        f64x4_t prot_c[MAX_PILLARS], rpv_c[MAX_PILLARS], p_c[MAX_PILLARS];
        f64x4_t pb[MAX_PILLARS], rb[MAX_PILLARS], pcb[MAX_PILLARS];

        const float64x2_t one = vdupq_n_f64(1.0);
        const float64x2_t zero = vdupq_n_f64(0.0);
        const float64x2_t bp1 = vdupq_n_f64(1e-4);
        const float64x2_t rec1 = vdupq_n_f64(0.01);
        const f64x4_t one4 = { one, one };
        const f64x4_t zero4 = { zero, zero };

        for (uint64_t i = 0; i < N; i += 4) {
            for (uint64_t j = 0; j < K; j++) r_cur[j] = load4(r_fwd + j * N, i, N);
            for (uint64_t k = 0; k < M; k++) s_cur[k] = load4(spreads + k * N, i, N);
            f64x4_t rec = load4(rec_arr, i, N);
            f64x4_t lgd = { vsubq_f64(one, rec.a), vsubq_f64(one, rec.b) };
            f64x4_t cpn = load4(cpn_arr, i, N);
            f64x4_t notl = load4(notl_arr, i, N);

            compute_rc = bootstrap_4d(dt_arr, acc_arr, pdt_arr, pend_arr, r_cur, s_cur,
                                      lgd, 0, M, one4, zero4, zero4, one4,
                                      lam, surv, prot_c, rpv_c, p_c);
            if (compute_rc != EXIT_OK) break;

            f64x4_t max_res = zero4;
            for (uint64_t k = 0; k < M; k++) {
                store4(out_haz + k * N, i, N, lam[k]);
                store4(out_surv + k * N, i, N, surv[k]);
                float64x2_t ms_a = vdivq_f64(vmulq_f64(lgd.a, prot_c[k].a), rpv_c[k].a);
                float64x2_t ms_b = vdivq_f64(vmulq_f64(lgd.b, prot_c[k].b), rpv_c[k].b);
                max_res.a = vmaxq_f64(max_res.a, vabsq_f64(vsubq_f64(ms_a, s_cur[k].a)));
                max_res.b = vmaxq_f64(max_res.b, vabsq_f64(vsubq_f64(ms_b, s_cur[k].b)));
            }

            /* Value-only CVA pass (phi1 only, matched 3-way |u| branch) */
            f64x4_t pc = one4, cva_acc = zero4;
            for (uint64_t k = 0; k < M; k++) {
                uint64_t j0 = (k == 0) ? 0ULL : pend_arr[k - 1];
                uint64_t j1 = pend_arr[k];
                f64x4_t lk = lam[k];
                for (uint64_t j = j0; j < j1; j++) {
                    float64x2_t dt = vdupq_n_f64(dt_arr[j]);
                    f64x4_t u = {
                        vmulq_f64(vaddq_f64(r_cur[j].a, lk.a), dt),
                        vmulq_f64(vaddq_f64(r_cur[j].b, lk.b), dt),
                    };
                    float64x2_t au_a = vabsq_f64(u.a), au_b = vabsq_f64(u.b);
                    double max_au = vmaxvq_f64(vmaxq_f64(au_a, au_b));
                    f64x4_t e, phi1;
                    if (__builtin_expect(max_au < TAYLOR_THRESH, 1)) {
                        float64x2_t u2_a = vmulq_f64(u.a, u.a), u2_b = vmulq_f64(u.b, u.b);
                        float64x2_t u4_a = vmulq_f64(u2_a, u2_a), u4_b = vmulq_f64(u2_b, u2_b);
                        phi1.a = estrin7_phi1(u.a, u2_a, u4_a);
                        phi1.b = estrin7_phi1(u.b, u2_b, u4_b);
                        e.a = vfmsq_f64(one, u.a, phi1.a);
                        e.b = vfmsq_f64(one, u.b, phi1.b);
                    } else if (vminvq_f64(vminq_f64(au_a, au_b)) >= TAYLOR_THRESH) {
                        f64x4_t nu = { vnegq_f64(u.a), vnegq_f64(u.b) };
                        e = neon_exp_4d(nu);
                        phi1.a = vdivq_f64(vsubq_f64(one, e.a), u.a);
                        phi1.b = vdivq_f64(vsubq_f64(one, e.b), u.b);
                    } else {
                        const float64x2_t v_thr = vdupq_n_f64(TAYLOR_THRESH);
                        uint64x2_t sm_a = vcltq_f64(au_a, v_thr), sm_b = vcltq_f64(au_b, v_thr);
                        float64x2_t u2_a = vmulq_f64(u.a, u.a), u2_b = vmulq_f64(u.b, u.b);
                        float64x2_t u4_a = vmulq_f64(u2_a, u2_a), u4_b = vmulq_f64(u2_b, u2_b);
                        float64x2_t p1t_a = estrin7_phi1(u.a, u2_a, u4_a), p1t_b = estrin7_phi1(u.b, u2_b, u4_b);
                        float64x2_t et_a = vfmsq_f64(one, u.a, p1t_a),     et_b = vfmsq_f64(one, u.b, p1t_b);
                        f64x4_t nu = { vnegq_f64(u.a), vnegq_f64(u.b) };
                        f64x4_t ec = neon_exp_4d(nu);
                        float64x2_t p1c_a = vdivq_f64(vsubq_f64(one, ec.a), vbslq_f64(sm_a, one, u.a));
                        float64x2_t p1c_b = vdivq_f64(vsubq_f64(one, ec.b), vbslq_f64(sm_b, one, u.b));
                        phi1.a = vbslq_f64(sm_a, p1t_a, p1c_a); phi1.b = vbslq_f64(sm_b, p1t_b, p1c_b);
                        e.a    = vbslq_f64(sm_a, et_a, ec.a);   e.b    = vbslq_f64(sm_b, et_b, ec.b);
                    }
                    float64x2_t ee = vdupq_n_f64(ee_arr[j]);
                    float64x2_t pj_a = vmulq_f64(vmulq_f64(lk.a, vmulq_f64(dt, pc.a)), phi1.a);
                    float64x2_t pj_b = vmulq_f64(vmulq_f64(lk.b, vmulq_f64(dt, pc.b)), phi1.b);
                    cva_acc.a = vfmaq_f64(cva_acc.a, ee, pj_a);
                    cva_acc.b = vfmaq_f64(cva_acc.b, ee, pj_b);
                    pc.a = vmulq_f64(pc.a, e.a);
                    pc.b = vmulq_f64(pc.b, e.b);
                }
            }

            f64x4_t rpv_t = rpv_c[target];
            f64x4_t prot_t = { vmulq_f64(lgd.a, prot_c[target].a), vmulq_f64(lgd.b, prot_c[target].b) };
            f64x4_t upf_t = { vfmsq_f64(prot_t.a, cpn.a, rpv_t.a), vfmsq_f64(prot_t.b, cpn.b, rpv_t.b) };

            store4(out_rpv_t, i, N, rpv_t);
            store4(out_prot_t, i, N, prot_t);
            store4(out_upf_t, i, N, upf_t);
            store4(out_jtd, i, N, (f64x4_t){
                vmulq_f64(notl.a, vsubq_f64(lgd.a, upf_t.a)),
                vmulq_f64(notl.b, vsubq_f64(lgd.b, upf_t.b)),
            });
            store4(out_cva, i, N, (f64x4_t){
                vmulq_f64(notl.a, vmulq_f64(lgd.a, cva_acc.a)),
                vmulq_f64(notl.b, vmulq_f64(lgd.b, cva_acc.b)),
            });
            store4(out_resid, i, N, max_res);
            store4(out_rpv_10y, i, N, rpv_c[M - 1]);
            store4(out_upf_10y, i, N, (f64x4_t){
                vfmsq_f64(vmulq_f64(lgd.a, prot_c[M - 1].a), cpn.a, rpv_c[M - 1].a),
                vfmsq_f64(vmulq_f64(lgd.b, prot_c[M - 1].b), cpn.b, rpv_c[M - 1].b),
            });

            /* Parallel CS01 */
            for (uint64_t k = 0; k <= target; k++) {
                s_bump[k].a = vaddq_f64(s_cur[k].a, bp1);
                s_bump[k].b = vaddq_f64(s_cur[k].b, bp1);
            }
            compute_rc = bootstrap_4d(dt_arr, acc_arr, pdt_arr, pend_arr, r_cur, s_bump,
                                      lgd, 0, target + 1, one4, zero4, zero4, one4,
                                      NULL, NULL, pb, rb, pcb);
            if (compute_rc != EXIT_OK) break;
            store4(out_cs01, i, N, (f64x4_t){
                vmulq_f64(notl.a, vsubq_f64(vfmsq_f64(vmulq_f64(lgd.a, pb[target].a), cpn.a, rb[target].a), upf_t.a)),
                vmulq_f64(notl.b, vsubq_f64(vfmsq_f64(vmulq_f64(lgd.b, pb[target].b), cpn.b, rb[target].b), upf_t.b)),
            });

            /* Parallel IR01 */
            for (uint64_t j = 0; j < pend_arr[target]; j++) {
                r_bump[j].a = vaddq_f64(r_cur[j].a, bp1);
                r_bump[j].b = vaddq_f64(r_cur[j].b, bp1);
            }
            compute_rc = bootstrap_4d(dt_arr, acc_arr, pdt_arr, pend_arr, r_bump, s_cur,
                                      lgd, 0, target + 1, one4, zero4, zero4, one4,
                                      NULL, NULL, pb, rb, pcb);
            if (compute_rc != EXIT_OK) break;
            store4(out_ir01, i, N, (f64x4_t){
                vmulq_f64(notl.a, vsubq_f64(vfmsq_f64(vmulq_f64(lgd.a, pb[target].a), cpn.a, rb[target].a), upf_t.a)),
                vmulq_f64(notl.b, vsubq_f64(vfmsq_f64(vmulq_f64(lgd.b, pb[target].b), cpn.b, rb[target].b), upf_t.b)),
            });

            /* Sticky-spread Recovery01 */
            f64x4_t lgd_b = {
                vsubq_f64(one, vaddq_f64(rec.a, rec1)),
                vsubq_f64(one, vaddq_f64(rec.b, rec1)),
            };
            compute_rc = bootstrap_4d(dt_arr, acc_arr, pdt_arr, pend_arr, r_cur, s_cur,
                                      lgd_b, 0, target + 1, one4, zero4, zero4, one4,
                                      NULL, NULL, pb, rb, pcb);
            if (compute_rc != EXIT_OK) break;
            store4(out_rec01, i, N, (f64x4_t){
                vmulq_f64(notl.a, vsubq_f64(vfmsq_f64(vmulq_f64(lgd_b.a, pb[target].a), cpn.a, rb[target].a), upf_t.a)),
                vmulq_f64(notl.b, vsubq_f64(vfmsq_f64(vmulq_f64(lgd_b.b, pb[target].b), cpn.b, rb[target].b), upf_t.b)),
            });

            /* Bucketed CS01 */
            for (uint64_t k = 0; k < M; k++) store4(out_bcs01 + k * N, i, N, zero4);
            for (uint64_t k = 0; k <= target; k++) {
                for (uint64_t m = k; m <= target; m++) s_bump[m] = s_cur[m];
                s_bump[k].a = vaddq_f64(s_bump[k].a, bp1);
                s_bump[k].b = vaddq_f64(s_bump[k].b, bp1);
                f64x4_t ip  = (k == 0) ? one4  : p_c[k - 1];
                f64x4_t ipr = (k == 0) ? zero4 : prot_c[k - 1];
                f64x4_t irv = (k == 0) ? zero4 : rpv_c[k - 1];
                f64x4_t isv = (k == 0) ? one4  : surv[k - 1];
                compute_rc = bootstrap_4d(dt_arr, acc_arr, pdt_arr, pend_arr, r_cur, s_bump,
                                          lgd, k, target + 1, ip, ipr, irv, isv,
                                          NULL, NULL, pb, rb, pcb);
                if (compute_rc != EXIT_OK) break;
                store4(out_bcs01 + k * N, i, N, (f64x4_t){
                    vmulq_f64(notl.a, vsubq_f64(vfmsq_f64(vmulq_f64(lgd.a, pb[target].a), cpn.a, rb[target].a), upf_t.a)),
                    vmulq_f64(notl.b, vsubq_f64(vfmsq_f64(vmulq_f64(lgd.b, pb[target].b), cpn.b, rb[target].b), upf_t.b)),
                });
            }
            if (compute_rc != EXIT_OK) break;
        }
    }

    uint64_t t1 = read_cntvct();
    if (compute_rc != EXIT_OK) {
        munmap(out_buf, out_map_len);
        munmap(st.in_buf, st.in_map_len);
        close(st.out_fd);
        close(st.in_fd);
        return compute_rc;
    }

    CdsOutputHeader oh;
    oh.magic = CDS_OUTPUT_MAGIC;
    oh.version = CDS_ABI_VERSION;
    oh.n_curves = N;
    oh.n_pillars = M;
    oh.target_pillar = target;
    oh.flags = flags;
    oh.elapsed_ticks = t1 - t0;
    oh.timer_freq = freq;
    memcpy(out_buf, &oh, sizeof(oh));

    rc = cds_io_write_and_close(&st, out_buf, out_size, n_out_doubles);
    munmap(out_buf, out_map_len);
    return rc;
}
