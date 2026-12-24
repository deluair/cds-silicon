/* Fair scalar C baseline for ISDA Standard Model CDS bootstrap & risk grid.
 * Compiled with: clang -O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize
 */

#include "cds_common.h"

static inline void phi_psi_chi_scalar(double u, double *e_out, double *phi1_out, double *psi_out, double *chi_out) {
    if (fabs(u) < TAYLOR_THRESH) {
        double phi1 = 1.0 - u * (0.5 - u * (1.0/6.0 - u * (1.0/24.0 - u * (1.0/120.0 -
                      u * (1.0/720.0 - u * (1.0/5040.0 - u * (1.0/40320.0 - u / 362880.0)))))));
        double psi  = 0.5 - u * (1.0/3.0 - u * (1.0/8.0 - u * (1.0/30.0 - u * (1.0/144.0 -
                      u * (1.0/840.0 - u * (1.0/5760.0 - u * (1.0/45360.0 - u / 403200.0)))))));
        double chi  = 1.0/3.0 - u * (0.25 - u * (0.1 - u * (1.0/36.0 - u * (1.0/168.0 -
                      u * (1.0/960.0 - u * (1.0/6480.0 - u * (1.0/50400.0 - u / 443520.0)))))));
        *e_out = 1.0 - u * phi1;
        *phi1_out = phi1;
        *psi_out = psi;
        *chi_out = chi;
        return;
    }
    double e = exp(-u);
    double inv_u = 1.0 / u;
    double phi1 = (1.0 - e) * inv_u;
    double psi  = (phi1 - e) * inv_u;
    double chi  = (2.0 * psi - e) * inv_u;
    *e_out = e;
    *phi1_out = phi1;
    *psi_out = psi;
    *chi_out = chi;
}

static inline void eval_pillar_scalar(
    const double *dt_arr, const double *acc_arr, const double *pdt_arr,
    const double *r_curve, uint64_t j0, uint64_t j1,
    double p_start, double lam,
    double *prot_o, double *dprot_o, double *rpv_o, double *drpv_o, double *pend_o
) {
    double p = p_start;
    double tau = 0.0;
    double prot = 0.0, dprot = 0.0, rpv = 0.0, drpv = 0.0;
    for (uint64_t j = j0; j < j1; j++) {
        double dt = dt_arr[j];
        double acc = acc_arr[j];
        double pdt = pdt_arr[j];
        double u = (r_curve[j] + lam) * dt;
        double e, phi1, psi, chi;
        phi_psi_chi_scalar(u, &e, &phi1, &psi, &chi);
        double p1 = p * e;
        double tau1 = tau + dt;
        double dt_p = dt * p;
        double ld_p = lam * dt_p;
        prot += ld_p * phi1;

        double one_m_lt = 1.0 - lam * tau;
        dprot += dt_p * (one_m_lt * phi1 - lam * dt * psi);

        double a_phi_d_psi = acc * phi1 + dt * psi;
        double fee_j = pdt * p1;
        rpv += fee_j + ld_p * a_phi_d_psi;
        drpv += -tau1 * fee_j + dt_p * (one_m_lt * a_phi_d_psi - lam * dt * (acc * psi + dt * chi));

        p = p1;
        tau = tau1;
    }
    *prot_o = prot;
    *dprot_o = dprot;
    *rpv_o = rpv;
    *drpv_o = drpv;
    *pend_o = p;
}

static int bootstrap_scalar(
    const double *dt_arr, const double *acc_arr, const double *pdt_arr,
    const uint64_t *pend_arr, const double *r_curve, const double *s_curve,
    double lgd, uint64_t start_p, uint64_t end_p,
    double p_prev, double prot_prev, double rpv_prev, double surv_prev,
    double *lam_out, double *surv_out, double *prot_cum, double *rpv_cum, double *p_cum
) {
    for (uint64_t k = start_p; k < end_p; k++) {
        uint64_t j0 = (k == 0) ? 0ULL : pend_arr[k - 1];
        uint64_t j1 = pend_arr[k];
        double sk = s_curve[k];

        double p0, dp0, r0, dr0, pe0;
        eval_pillar_scalar(dt_arr, acc_arr, pdt_arr, r_curve, j0, j1, p_prev, 0.0, &p0, &dp0, &r0, &dr0, &pe0);
        double f0 = lgd * prot_prev - sk * (rpv_prev + r0);
        if (f0 > 1e-15) return EXIT_NEG_HAZARD;

        double ph, dph, rh, drh, peh;
        eval_pillar_scalar(dt_arr, acc_arr, pdt_arr, r_curve, j0, j1, p_prev, MAX_HAZARD, &ph, &dph, &rh, &drh, &peh);
        double fhi = lgd * (prot_prev + ph) - sk * (rpv_prev + rh);
        if (fhi < 0.0) return EXIT_NO_CONVERGE;

        double lo = 0.0, hi = MAX_HAZARD;
        double lam = sk / lgd;
        if (lam < 1e-8) lam = 1e-8;
        if (lam > MAX_HAZARD * 0.5) lam = MAX_HAZARD * 0.5;

        double pk = 0.0, dpk = 0.0, rk = 0.0, drk = 0.0, p_end = p_prev;
        int conv = 0;
        for (int it = 0; it < 40; it++) {
            eval_pillar_scalar(dt_arr, acc_arr, pdt_arr, r_curve, j0, j1, p_prev, lam, &pk, &dpk, &rk, &drk, &p_end);
            double f = lgd * (prot_prev + pk) - sk * (rpv_prev + rk);
            double df = lgd * dpk - sk * drk;
            if (f < 0.0) lo = lam; else hi = lam;
            if (fabs(f) < 1e-15 || (hi - lo) < 1e-15) {
                conv = 1;
                break;
            }
            if (df > 1e-18) {
                double cand = lam - f / df;
                if (cand > lo && cand < hi) lam = cand;
                else lam = 0.5 * (lo + hi);
            } else {
                lam = 0.5 * (lo + hi);
            }
        }
        if (!conv) {
            eval_pillar_scalar(dt_arr, acc_arr, pdt_arr, r_curve, j0, j1, p_prev, lam, &pk, &dpk, &rk, &drk, &p_end);
            double f = lgd * (prot_prev + pk) - sk * (rpv_prev + rk);
            if (fabs(f) > 1e-12) return EXIT_NO_CONVERGE;
        }

        double dt_p = 0.0;
        for (uint64_t j = j0; j < j1; j++) dt_p += dt_arr[j];
        surv_prev *= exp(-lam * dt_p);
        prot_prev += pk;
        rpv_prev += rk;
        p_prev = p_end;

        if (lam_out) lam_out[k] = lam;
        if (surv_out) surv_out[k] = surv_prev;
        prot_cum[k] = prot_prev;
        rpv_cum[k] = rpv_prev;
        p_cum[k] = p_prev;
    }
    return EXIT_OK;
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
        for (uint64_t i = 0; i < N; i++) {
            exp_out[i] = exp(exp_in[i]);
            ln_out[i] = log(ln_in[i]);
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

        double r_cur[MAX_INTERVALS], r_bump[MAX_INTERVALS];
        double s_cur[MAX_PILLARS], s_bump[MAX_PILLARS];
        double lam[MAX_PILLARS], surv[MAX_PILLARS];
        double prot_c[MAX_PILLARS], rpv_c[MAX_PILLARS], p_c[MAX_PILLARS];
        double pb[MAX_PILLARS], rb[MAX_PILLARS], pcb[MAX_PILLARS];

        for (uint64_t i = 0; i < N; i++) {
            for (uint64_t j = 0; j < K; j++) r_cur[j] = r_fwd[j * N + i];
            for (uint64_t k = 0; k < M; k++) s_cur[k] = spreads[k * N + i];
            double rec = rec_arr[i];
            double lgd = 1.0 - rec;
            double cpn = cpn_arr[i];
            double notl = notl_arr[i];

            compute_rc = bootstrap_scalar(dt_arr, acc_arr, pdt_arr, pend_arr, r_cur, s_cur,
                                          lgd, 0, M, 1.0, 0.0, 0.0, 1.0,
                                          lam, surv, prot_c, rpv_c, p_c);
            if (compute_rc != EXIT_OK) break;

            double max_res = 0.0;
            for (uint64_t k = 0; k < M; k++) {
                out_haz[k * N + i] = lam[k];
                out_surv[k * N + i] = surv[k];
                double ms = (lgd * prot_c[k]) / rpv_c[k];
                double err = fabs(ms - s_cur[k]);
                if (err > max_res) max_res = err;
            }

            /* CVA pass */
            double pc = 1.0, cva_acc = 0.0;
            for (uint64_t k = 0; k < M; k++) {
                uint64_t j0 = (k == 0) ? 0ULL : pend_arr[k - 1];
                uint64_t j1 = pend_arr[k];
                double lk = lam[k];
                for (uint64_t j = j0; j < j1; j++) {
                    double dt = dt_arr[j];
                    double u = (r_cur[j] + lk) * dt;
                    double e, phi1, psi, chi;
                    phi_psi_chi_scalar(u, &e, &phi1, &psi, &chi);
                    cva_acc += ee_arr[j] * (lk * dt * pc * phi1);
                    pc *= e;
                }
            }

            double rpv_t = rpv_c[target];
            double prot_t = lgd * prot_c[target];
            double upf_t = prot_t - cpn * rpv_t;

            out_rpv_t[i] = rpv_t;
            out_prot_t[i] = prot_t;
            out_upf_t[i] = upf_t;
            out_jtd[i] = notl * (lgd - upf_t);
            out_cva[i] = notl * lgd * cva_acc;
            out_resid[i] = max_res;
            out_rpv_10y[i] = rpv_c[M - 1];
            out_upf_10y[i] = lgd * prot_c[M - 1] - cpn * rpv_c[M - 1];

            /* Parallel CS01 (+1 bp all pillars up to target) */
            for (uint64_t k = 0; k <= target; k++) s_bump[k] = s_cur[k] + 1e-4;
            compute_rc = bootstrap_scalar(dt_arr, acc_arr, pdt_arr, pend_arr, r_cur, s_bump,
                                          lgd, 0, target + 1, 1.0, 0.0, 0.0, 1.0,
                                          NULL, NULL, pb, rb, pcb);
            if (compute_rc != EXIT_OK) break;
            out_cs01[i] = notl * ((lgd * pb[target] - cpn * rb[target]) - upf_t);

            /* Parallel IR01 (+1 bp forward rates) */
            for (uint64_t j = 0; j < pend_arr[target]; j++) r_bump[j] = r_cur[j] + 1e-4;
            compute_rc = bootstrap_scalar(dt_arr, acc_arr, pdt_arr, pend_arr, r_bump, s_cur,
                                          lgd, 0, target + 1, 1.0, 0.0, 0.0, 1.0,
                                          NULL, NULL, pb, rb, pcb);
            if (compute_rc != EXIT_OK) break;
            out_ir01[i] = notl * ((lgd * pb[target] - cpn * rb[target]) - upf_t);

            /* Sticky-spread Recovery01 (+1% recovery) */
            double lgd_b = 1.0 - (rec + 0.01);
            compute_rc = bootstrap_scalar(dt_arr, acc_arr, pdt_arr, pend_arr, r_cur, s_cur,
                                          lgd_b, 0, target + 1, 1.0, 0.0, 0.0, 1.0,
                                          NULL, NULL, pb, rb, pcb);
            if (compute_rc != EXIT_OK) break;
            out_rec01[i] = notl * ((lgd_b * pb[target] - cpn * rb[target]) - upf_t);

            /* Bucketed CS01 */
            for (uint64_t k = 0; k < M; k++) out_bcs01[k * N + i] = 0.0;
            for (uint64_t k = 0; k <= target; k++) {
                for (uint64_t m = k; m <= target; m++) s_bump[m] = s_cur[m];
                s_bump[k] += 1e-4;
                double ip = (k == 0) ? 1.0 : p_c[k - 1];
                double ipr = (k == 0) ? 0.0 : prot_c[k - 1];
                double irv = (k == 0) ? 0.0 : rpv_c[k - 1];
                double isv = (k == 0) ? 1.0 : surv[k - 1];
                compute_rc = bootstrap_scalar(dt_arr, acc_arr, pdt_arr, pend_arr, r_cur, s_bump,
                                              lgd, k, target + 1, ip, ipr, irv, isv,
                                              NULL, NULL, pb, rb, pcb);
                if (compute_rc != EXIT_OK) break;
                out_bcs01[k * N + i] = notl * ((lgd * pb[target] - cpn * rb[target]) - upf_t);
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
