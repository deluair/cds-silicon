/* Fair NEON-C baseline (<arm_neon.h>, 2-curve float64x2_t vectorization,
 * inline Estrin exp_2d/ln_2d, exact same algorithm and timer boundaries).
 * Compiled with: clang -O3 -mcpu=native
 */

#include <arm_neon.h>
#include "cds_common.h"

static inline float64x2_t neon_exp_2d(float64x2_t x) {
    const float64x2_t c_min = vdupq_n_f64(-745.1332191019412);
    const float64x2_t c_max = vdupq_n_f64(709.782712893384);
    const float64x2_t inv_ln2 = vdupq_n_f64(1.44269504088896340736);
    const float64x2_t ln2_hi = vdupq_n_f64(0.69314718055966295651160180568695068359375);
    const float64x2_t ln2_lo = vdupq_n_f64(2.8235290563031577122588448175013436025525412068e-13);

    uint64x2_t under = vcltq_f64(x, c_min);
    float64x2_t xc = vmaxq_f64(vminq_f64(x, c_max), c_min);

    float64x2_t kf = vrndnq_f64(vmulq_f64(xc, inv_ln2));
    int64x2_t k = vcvtnq_s64_f64(kf);

    float64x2_t r = vfmsq_f64(xc, kf, ln2_hi);
    r = vfmsq_f64(r, kf, ln2_lo);

    /* Degree-13 Estrin polynomial for exp(r) on |r| <= 0.3466 (< 1 ULP) */
    float64x2_t r2 = vmulq_f64(r, r);
    float64x2_t r4 = vmulq_f64(r2, r2);
    float64x2_t r8 = vmulq_f64(r4, r4);

    float64x2_t p01 = vaddq_f64(vdupq_n_f64(1.0), r);
    float64x2_t p23 = vfmaq_f64(vdupq_n_f64(1.0/2.0), r, vdupq_n_f64(1.0/6.0));
    float64x2_t p45 = vfmaq_f64(vdupq_n_f64(1.0/24.0), r, vdupq_n_f64(1.0/120.0));
    float64x2_t p67 = vfmaq_f64(vdupq_n_f64(1.0/720.0), r, vdupq_n_f64(1.0/5040.0));
    float64x2_t p89 = vfmaq_f64(vdupq_n_f64(1.0/40320.0), r, vdupq_n_f64(1.0/362880.0));
    float64x2_t pAB = vfmaq_f64(vdupq_n_f64(1.0/3628800.0), r, vdupq_n_f64(1.0/39916800.0));
    float64x2_t pCD = vfmaq_f64(vdupq_n_f64(1.0/479001600.0), r, vdupq_n_f64(1.0/6227020800.0));

    float64x2_t q0 = vfmaq_f64(p01, r2, p23);
    float64x2_t q1 = vfmaq_f64(p45, r2, p67);
    float64x2_t q2 = vfmaq_f64(p89, r2, pAB);
    float64x2_t q3 = pCD;

    float64x2_t w0 = vfmaq_f64(q0, r4, q1);
    float64x2_t w1 = vfmaq_f64(q2, r4, q3);
    float64x2_t poly = vfmaq_f64(w0, r8, w1);

    /* Split-k scaling: k1 = k >> 1, k2 = k - k1 -> both normal IEEE-754 exponents */
    int64x2_t k1 = vshrq_n_s64(k, 1);
    int64x2_t k2 = vsubq_s64(k, k1);
    int64x2_t bias = vdupq_n_s64(1023);
    float64x2_t s1 = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(k1, bias), 52));
    float64x2_t s2 = vreinterpretq_f64_s64(vshlq_n_s64(vaddq_s64(k2, bias), 52));
    float64x2_t res = vmulq_f64(vmulq_f64(poly, s1), s2);
    return vbslq_f64(under, vdupq_n_f64(0.0), res);
}

static inline float64x2_t neon_ln_2d(float64x2_t x) {
    /* Branchless 2^54 subnormal-safe normalization (handles down to 5e-324) */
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
    e_int = vsubq_s64(e_int, vreinterpretq_s64_u64(ge)); /* ge == -1 when true -> adds 1 */

    float64x2_t f = vsubq_f64(m, one);
    float64x2_t t = vdivq_f64(f, vaddq_f64(m, one));
    float64x2_t s = vmulq_f64(t, t);
    float64x2_t s2 = vmulq_f64(s, s);
    float64x2_t s4 = vmulq_f64(s2, s2);
    float64x2_t s8 = vmulq_f64(s4, s4);

    /* 2*t*(1 + s/3 + s^2/5 + ... + s^9/19) */
    float64x2_t c01 = vfmaq_f64(one, s, vdupq_n_f64(1.0/3.0));
    float64x2_t c23 = vfmaq_f64(vdupq_n_f64(1.0/5.0), s, vdupq_n_f64(1.0/7.0));
    float64x2_t c45 = vfmaq_f64(vdupq_n_f64(1.0/9.0), s, vdupq_n_f64(1.0/11.0));
    float64x2_t c67 = vfmaq_f64(vdupq_n_f64(1.0/13.0), s, vdupq_n_f64(1.0/15.0));
    float64x2_t c89 = vfmaq_f64(vdupq_n_f64(1.0/17.0), s, vdupq_n_f64(1.0/19.0));

    float64x2_t p0 = vfmaq_f64(c01, s2, c23);
    float64x2_t p1 = vfmaq_f64(c45, s2, c67);
    float64x2_t poly = vfmaq_f64(vfmaq_f64(p0, s4, p1), s8, c89);
    float64x2_t ln_m = vmulq_f64(vaddq_f64(t, t), poly);

    float64x2_t ef = vcvtq_f64_s64(e_int);
    return vfmaq_f64(vfmaq_f64(ln_m, ef, ln2_lo), ef, ln2_hi);
}

static inline void phi_psi_chi_2d(
    float64x2_t u,
    float64x2_t *e_out, float64x2_t *phi1_out, float64x2_t *psi_out, float64x2_t *chi_out
) {
    float64x2_t au = vabsq_f64(u);
    uint64x2_t small = vcltq_f64(au, vdupq_n_f64(TAYLOR_THRESH));
    uint64_t any_big = (vgetq_lane_u64(small, 0) & vgetq_lane_u64(small, 1)) == 0ULL;

    /* Fast path: both lanes in |u| < 0.05 (all IG + BB/B intervals) */
    float64x2_t u2 = vmulq_f64(u, u);
    float64x2_t u4 = vmulq_f64(u2, u2);
    float64x2_t u8 = vmulq_f64(u4, u4);

    /* Estrin degree-8 for phi1, psi, chi */
    float64x2_t phi1_t = vfmaq_f64(
        vfmaq_f64(
            vfmaq_f64(vfmaq_f64(vdupq_n_f64(1.0), u, vdupq_n_f64(-1.0/2.0)),
                      u2, vfmaq_f64(vdupq_n_f64(1.0/6.0), u, vdupq_n_f64(-1.0/24.0))),
            u4,
            vfmaq_f64(vfmaq_f64(vdupq_n_f64(1.0/120.0), u, vdupq_n_f64(-1.0/720.0)),
                      u2, vfmaq_f64(vdupq_n_f64(1.0/5040.0), u, vdupq_n_f64(-1.0/40320.0)))
        ),
        u8, vdupq_n_f64(1.0/362880.0));

    float64x2_t psi_t = vfmaq_f64(
        vfmaq_f64(
            vfmaq_f64(vfmaq_f64(vdupq_n_f64(1.0/2.0), u, vdupq_n_f64(-1.0/3.0)),
                      u2, vfmaq_f64(vdupq_n_f64(1.0/8.0), u, vdupq_n_f64(-1.0/30.0))),
            u4,
            vfmaq_f64(vfmaq_f64(vdupq_n_f64(1.0/144.0), u, vdupq_n_f64(-1.0/840.0)),
                      u2, vfmaq_f64(vdupq_n_f64(1.0/5760.0), u, vdupq_n_f64(-1.0/45360.0)))
        ),
        u8, vdupq_n_f64(1.0/403200.0));

    float64x2_t chi_t = vfmaq_f64(
        vfmaq_f64(
            vfmaq_f64(vfmaq_f64(vdupq_n_f64(1.0/3.0), u, vdupq_n_f64(-1.0/4.0)),
                      u2, vfmaq_f64(vdupq_n_f64(1.0/10.0), u, vdupq_n_f64(-1.0/36.0))),
            u4,
            vfmaq_f64(vfmaq_f64(vdupq_n_f64(1.0/168.0), u, vdupq_n_f64(-1.0/960.0)),
                      u2, vfmaq_f64(vdupq_n_f64(1.0/6480.0), u, vdupq_n_f64(-1.0/50400.0)))
        ),
        u8, vdupq_n_f64(1.0/443520.0));

    float64x2_t e_t = vfmsq_f64(vdupq_n_f64(1.0), u, phi1_t);
    if (!any_big) {
        *e_out = e_t;
        *phi1_out = phi1_t;
        *psi_out = psi_t;
        *chi_out = chi_t;
        return;
    }

    /* Closed form using inline neon_exp_2d for |u| >= 0.05 */
    float64x2_t e_c = neon_exp_2d(vnegq_f64(u));
    float64x2_t safe_u = vbslq_f64(small, vdupq_n_f64(1.0), u);
    float64x2_t inv_u = vdivq_f64(vdupq_n_f64(1.0), safe_u);
    float64x2_t phi1_c = vmulq_f64(vsubq_f64(vdupq_n_f64(1.0), e_c), inv_u);
    float64x2_t psi_c = vmulq_f64(vsubq_f64(phi1_c, e_c), inv_u);
    float64x2_t chi_c = vmulq_f64(vsubq_f64(vaddq_f64(psi_c, psi_c), e_c), inv_u);

    *e_out = vbslq_f64(small, e_t, e_c);
    *phi1_out = vbslq_f64(small, phi1_t, phi1_c);
    *psi_out = vbslq_f64(small, psi_t, psi_c);
    *chi_out = vbslq_f64(small, chi_t, chi_c);
}

static inline void eval_pillar_2d(
    const double *dt_arr, const double *acc_arr, const double *pdt_arr,
    const float64x2_t *r_vec, uint64_t j0, uint64_t j1,
    float64x2_t p_start, float64x2_t lam,
    float64x2_t *prot_o, float64x2_t *dprot_o, float64x2_t *rpv_o, float64x2_t *drpv_o, float64x2_t *pend_o
) {
    float64x2_t p = p_start;
    float64x2_t tau = vdupq_n_f64(0.0);
    float64x2_t prot = vdupq_n_f64(0.0);
    float64x2_t dprot = vdupq_n_f64(0.0);
    float64x2_t rpv = vdupq_n_f64(0.0);
    float64x2_t drpv = vdupq_n_f64(0.0);
    const float64x2_t one = vdupq_n_f64(1.0);

    for (uint64_t j = j0; j < j1; j++) {
        float64x2_t dt = vdupq_n_f64(dt_arr[j]);
        float64x2_t acc = vdupq_n_f64(acc_arr[j]);
        float64x2_t pdt = vdupq_n_f64(pdt_arr[j]);
        float64x2_t u = vmulq_f64(vaddq_f64(r_vec[j], lam), dt);

        float64x2_t e, phi1, psi, chi;
        phi_psi_chi_2d(u, &e, &phi1, &psi, &chi);

        float64x2_t p1 = vmulq_f64(p, e);
        float64x2_t tau1 = vaddq_f64(tau, dt);
        float64x2_t dt_p = vmulq_f64(dt, p);
        float64x2_t ld_p = vmulq_f64(lam, dt_p);
        prot = vfmaq_f64(prot, ld_p, phi1);

        float64x2_t one_m_lt = vfmsq_f64(one, lam, tau);
        float64x2_t lam_dt = vmulq_f64(lam, dt);
        dprot = vfmaq_f64(dprot, dt_p, vfmsq_f64(vmulq_f64(one_m_lt, phi1), lam_dt, psi));

        float64x2_t a_phi_d_psi = vfmaq_f64(vmulq_f64(acc, phi1), dt, psi);
        float64x2_t fee_j = vmulq_f64(pdt, p1);
        rpv = vaddq_f64(rpv, vfmaq_f64(fee_j, ld_p, a_phi_d_psi));

        float64x2_t inner = vfmsq_f64(vmulq_f64(one_m_lt, a_phi_d_psi),
                                      lam_dt, vfmaq_f64(vmulq_f64(acc, psi), dt, chi));
        drpv = vfmaq_f64(vfmsq_f64(drpv, tau1, fee_j), dt_p, inner);

        p = p1;
        tau = tau1;
    }
    *prot_o = prot;
    *dprot_o = dprot;
    *rpv_o = rpv;
    *drpv_o = drpv;
    *pend_o = p;
}

static int bootstrap_2d(
    const double *dt_arr, const double *acc_arr, const double *pdt_arr,
    const uint64_t *pend_arr, const float64x2_t *r_vec, const float64x2_t *s_vec,
    float64x2_t lgd, uint64_t start_p, uint64_t end_p,
    float64x2_t p_prev, float64x2_t prot_prev, float64x2_t rpv_prev, float64x2_t surv_prev,
    float64x2_t *lam_out, float64x2_t *surv_out, float64x2_t *prot_cum, float64x2_t *rpv_cum, float64x2_t *p_cum
) {
    const float64x2_t zero = vdupq_n_f64(0.0);
    const float64x2_t half = vdupq_n_f64(0.5);
    const float64x2_t v_maxh = vdupq_n_f64(MAX_HAZARD);
    const float64x2_t v_f0_eps = vdupq_n_f64(1e-15);
    const float64x2_t v_tol = vdupq_n_f64(1e-15);
    const float64x2_t v_df_eps = vdupq_n_f64(1e-18);
    const float64x2_t v_lo_init = vdupq_n_f64(1e-8);
    const float64x2_t v_hi_init = vdupq_n_f64(MAX_HAZARD * 0.5);

    for (uint64_t k = start_p; k < end_p; k++) {
        uint64_t j0 = (k == 0) ? 0ULL : pend_arr[k - 1];
        uint64_t j1 = pend_arr[k];
        float64x2_t sk = s_vec[k];

        float64x2_t p0, dp0, r0, dr0, pe0;
        eval_pillar_2d(dt_arr, acc_arr, pdt_arr, r_vec, j0, j1, p_prev, zero, &p0, &dp0, &r0, &dr0, &pe0);
        float64x2_t f0 = vfmsq_f64(vmulq_f64(lgd, prot_prev), sk, vaddq_f64(rpv_prev, r0));
        uint64x2_t neg_mask = vcgtq_f64(f0, v_f0_eps);
        if ((vgetq_lane_u64(neg_mask, 0) | vgetq_lane_u64(neg_mask, 1)) != 0ULL) {
            return EXIT_NEG_HAZARD;
        }

        float64x2_t ph, dph, rh, drh, peh;
        eval_pillar_2d(dt_arr, acc_arr, pdt_arr, r_vec, j0, j1, p_prev, v_maxh, &ph, &dph, &rh, &drh, &peh);
        float64x2_t fhi = vfmsq_f64(vmulq_f64(lgd, vaddq_f64(prot_prev, ph)), sk, vaddq_f64(rpv_prev, rh));
        uint64x2_t hi_bad = vcltq_f64(fhi, zero);
        if ((vgetq_lane_u64(hi_bad, 0) | vgetq_lane_u64(hi_bad, 1)) != 0ULL) {
            return EXIT_NO_CONVERGE;
        }

        float64x2_t lo = zero;
        float64x2_t hi = v_maxh;
        float64x2_t lam = vminq_f64(vmaxq_f64(vdivq_f64(sk, lgd), v_lo_init), v_hi_init);

        float64x2_t pk = zero, dpk = zero, rk = zero, drk = zero, p_end = p_prev;
        int conv = 0;
        for (int it = 0; it < 40; it++) {
            eval_pillar_2d(dt_arr, acc_arr, pdt_arr, r_vec, j0, j1, p_prev, lam, &pk, &dpk, &rk, &drk, &p_end);
            float64x2_t f = vfmsq_f64(vmulq_f64(lgd, vaddq_f64(prot_prev, pk)), sk, vaddq_f64(rpv_prev, rk));
            float64x2_t df = vfmsq_f64(vmulq_f64(lgd, dpk), sk, drk);

            uint64x2_t f_neg = vcltq_f64(f, zero);
            lo = vbslq_f64(f_neg, lam, lo);
            hi = vbslq_f64(f_neg, hi, lam);

            uint64x2_t done_f = vcltq_f64(vabsq_f64(f), v_tol);
            uint64x2_t done_b = vcltq_f64(vsubq_f64(hi, lo), v_tol);
            uint64x2_t done = vorrq_u64(done_f, done_b);
            if ((vgetq_lane_u64(done, 0) & vgetq_lane_u64(done, 1)) != 0ULL) {
                conv = 1;
                break;
            }

            float64x2_t mid = vmulq_f64(half, vaddq_f64(lo, hi));
            uint64x2_t df_ok = vcgtq_f64(df, v_df_eps);
            float64x2_t safe_df = vbslq_f64(df_ok, df, vdupq_n_f64(1.0));
            float64x2_t cand = vsubq_f64(lam, vdivq_f64(f, safe_df));
            uint64x2_t in_b = vandq_u64(vcgtq_f64(cand, lo), vcltq_f64(cand, hi));
            uint64x2_t use_n = vandq_u64(df_ok, in_b);
            float64x2_t next_lam = vbslq_f64(use_n, cand, mid);
            lam = vbslq_f64(done, lam, next_lam);
        }
        if (!conv) {
            eval_pillar_2d(dt_arr, acc_arr, pdt_arr, r_vec, j0, j1, p_prev, lam, &pk, &dpk, &rk, &drk, &p_end);
            float64x2_t f = vfmsq_f64(vmulq_f64(lgd, vaddq_f64(prot_prev, pk)), sk, vaddq_f64(rpv_prev, rk));
            uint64x2_t bad = vcgtq_f64(vabsq_f64(f), vdupq_n_f64(1e-12));
            if ((vgetq_lane_u64(bad, 0) | vgetq_lane_u64(bad, 1)) != 0ULL) {
                return EXIT_NO_CONVERGE;
            }
        }

        double dt_p = 0.0;
        for (uint64_t j = j0; j < j1; j++) dt_p += dt_arr[j];
        surv_prev = vmulq_f64(surv_prev, neon_exp_2d(vmulq_f64(vnegq_f64(lam), vdupq_n_f64(dt_p))));
        prot_prev = vaddq_f64(prot_prev, pk);
        rpv_prev = vaddq_f64(rpv_prev, rk);
        p_prev = p_end;

        if (lam_out) lam_out[k] = lam;
        if (surv_out) surv_out[k] = surv_prev;
        prot_cum[k] = prot_prev;
        rpv_cum[k] = rpv_prev;
        p_cum[k] = p_prev;
    }
    return EXIT_OK;
}

static inline float64x2_t load_pair(const double *arr, uint64_t i, uint64_t N) {
    if (i + 1 < N) return vld1q_f64(arr + i);
    return vdupq_n_f64(arr[i]);
}

static inline void store_pair(double *arr, uint64_t i, uint64_t N, float64x2_t v) {
    if (i + 1 < N) {
        vst1q_f64(arr + i, v);
    } else {
        arr[i] = vgetq_lane_f64(v, 0);
    }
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
        for (uint64_t i = 0; i < N; i += 2) {
            float64x2_t xe = load_pair(exp_in, i, N);
            float64x2_t xl = load_pair(ln_in, i, N);
            store_pair(exp_out, i, N, neon_exp_2d(xe));
            store_pair(ln_out, i, N, neon_ln_2d(xl));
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

        float64x2_t r_cur[MAX_INTERVALS], r_bump[MAX_INTERVALS];
        float64x2_t s_cur[MAX_PILLARS], s_bump[MAX_PILLARS];
        float64x2_t lam[MAX_PILLARS], surv[MAX_PILLARS];
        float64x2_t prot_c[MAX_PILLARS], rpv_c[MAX_PILLARS], p_c[MAX_PILLARS];
        float64x2_t pb[MAX_PILLARS], rb[MAX_PILLARS], pcb[MAX_PILLARS];

        const float64x2_t one = vdupq_n_f64(1.0);
        const float64x2_t zero = vdupq_n_f64(0.0);
        const float64x2_t bp1 = vdupq_n_f64(1e-4);
        const float64x2_t rec1 = vdupq_n_f64(0.01);

        for (uint64_t i = 0; i < N; i += 2) {
            for (uint64_t j = 0; j < K; j++) r_cur[j] = load_pair(r_fwd + j * N, i, N);
            for (uint64_t k = 0; k < M; k++) s_cur[k] = load_pair(spreads + k * N, i, N);
            float64x2_t rec = load_pair(rec_arr, i, N);
            float64x2_t lgd = vsubq_f64(one, rec);
            float64x2_t cpn = load_pair(cpn_arr, i, N);
            float64x2_t notl = load_pair(notl_arr, i, N);

            compute_rc = bootstrap_2d(dt_arr, acc_arr, pdt_arr, pend_arr, r_cur, s_cur,
                                      lgd, 0, M, one, zero, zero, one,
                                      lam, surv, prot_c, rpv_c, p_c);
            if (compute_rc != EXIT_OK) break;

            float64x2_t max_res = zero;
            for (uint64_t k = 0; k < M; k++) {
                store_pair(out_haz + k * N, i, N, lam[k]);
                store_pair(out_surv + k * N, i, N, surv[k]);
                float64x2_t ms = vdivq_f64(vmulq_f64(lgd, prot_c[k]), rpv_c[k]);
                max_res = vmaxq_f64(max_res, vabsq_f64(vsubq_f64(ms, s_cur[k])));
            }

            /* CVA pass */
            float64x2_t pc = one, cva_acc = zero;
            for (uint64_t k = 0; k < M; k++) {
                uint64_t j0 = (k == 0) ? 0ULL : pend_arr[k - 1];
                uint64_t j1 = pend_arr[k];
                float64x2_t lk = lam[k];
                for (uint64_t j = j0; j < j1; j++) {
                    float64x2_t dt = vdupq_n_f64(dt_arr[j]);
                    float64x2_t u = vmulq_f64(vaddq_f64(r_cur[j], lk), dt);
                    float64x2_t e, phi1, psi, chi;
                    phi_psi_chi_2d(u, &e, &phi1, &psi, &chi);
                    float64x2_t pj = vmulq_f64(vmulq_f64(lk, vmulq_f64(dt, pc)), phi1);
                    cva_acc = vfmaq_f64(cva_acc, vdupq_n_f64(ee_arr[j]), pj);
                    pc = vmulq_f64(pc, e);
                }
            }

            float64x2_t rpv_t = rpv_c[target];
            float64x2_t prot_t = vmulq_f64(lgd, prot_c[target]);
            float64x2_t upf_t = vfmsq_f64(prot_t, cpn, rpv_t);

            store_pair(out_rpv_t, i, N, rpv_t);
            store_pair(out_prot_t, i, N, prot_t);
            store_pair(out_upf_t, i, N, upf_t);
            store_pair(out_jtd, i, N, vmulq_f64(notl, vsubq_f64(lgd, upf_t)));
            store_pair(out_cva, i, N, vmulq_f64(notl, vmulq_f64(lgd, cva_acc)));
            store_pair(out_resid, i, N, max_res);
            store_pair(out_rpv_10y, i, N, rpv_c[M - 1]);
            store_pair(out_upf_10y, i, N, vfmsq_f64(vmulq_f64(lgd, prot_c[M - 1]), cpn, rpv_c[M - 1]));

            /* Parallel CS01 */
            for (uint64_t k = 0; k <= target; k++) s_bump[k] = vaddq_f64(s_cur[k], bp1);
            compute_rc = bootstrap_2d(dt_arr, acc_arr, pdt_arr, pend_arr, r_cur, s_bump,
                                      lgd, 0, target + 1, one, zero, zero, one,
                                      NULL, NULL, pb, rb, pcb);
            if (compute_rc != EXIT_OK) break;
            float64x2_t up_cs = vfmsq_f64(vmulq_f64(lgd, pb[target]), cpn, rb[target]);
            store_pair(out_cs01, i, N, vmulq_f64(notl, vsubq_f64(up_cs, upf_t)));

            /* Parallel IR01 */
            for (uint64_t j = 0; j < pend_arr[target]; j++) r_bump[j] = vaddq_f64(r_cur[j], bp1);
            compute_rc = bootstrap_2d(dt_arr, acc_arr, pdt_arr, pend_arr, r_bump, s_cur,
                                      lgd, 0, target + 1, one, zero, zero, one,
                                      NULL, NULL, pb, rb, pcb);
            if (compute_rc != EXIT_OK) break;
            float64x2_t up_ir = vfmsq_f64(vmulq_f64(lgd, pb[target]), cpn, rb[target]);
            store_pair(out_ir01, i, N, vmulq_f64(notl, vsubq_f64(up_ir, upf_t)));

            /* Sticky-spread Recovery01 */
            float64x2_t lgd_b = vsubq_f64(one, vaddq_f64(rec, rec1));
            compute_rc = bootstrap_2d(dt_arr, acc_arr, pdt_arr, pend_arr, r_cur, s_cur,
                                      lgd_b, 0, target + 1, one, zero, zero, one,
                                      NULL, NULL, pb, rb, pcb);
            if (compute_rc != EXIT_OK) break;
            float64x2_t up_rc = vfmsq_f64(vmulq_f64(lgd_b, pb[target]), cpn, rb[target]);
            store_pair(out_rec01, i, N, vmulq_f64(notl, vsubq_f64(up_rc, upf_t)));

            /* Bucketed CS01 */
            for (uint64_t k = 0; k < M; k++) store_pair(out_bcs01 + k * N, i, N, zero);
            for (uint64_t k = 0; k <= target; k++) {
                for (uint64_t m = k; m <= target; m++) s_bump[m] = s_cur[m];
                s_bump[k] = vaddq_f64(s_bump[k], bp1);
                float64x2_t ip = (k == 0) ? one : p_c[k - 1];
                float64x2_t ipr = (k == 0) ? zero : prot_c[k - 1];
                float64x2_t irv = (k == 0) ? zero : rpv_c[k - 1];
                float64x2_t isv = (k == 0) ? one : surv[k - 1];
                compute_rc = bootstrap_2d(dt_arr, acc_arr, pdt_arr, pend_arr, r_cur, s_bump,
                                          lgd, k, target + 1, ip, ipr, irv, isv,
                                          NULL, NULL, pb, rb, pcb);
                if (compute_rc != EXIT_OK) break;
                float64x2_t up_b = vfmsq_f64(vmulq_f64(lgd, pb[target]), cpn, rb[target]);
                store_pair(out_bcs01 + k * N, i, N, vmulq_f64(notl, vsubq_f64(up_b, upf_t)));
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
