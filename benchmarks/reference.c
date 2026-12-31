/*
 * Clang -O3 C reference implementation of the OccBin guess-and-verify
 * backward recursion & multi-period simulation kernel (Guerrieri & Iacoviello 2015).
 *
 * Uses column-major dense storage, zero-allocation hot loop, partial-pivoting LU,
 * warm-started regime shifting, and cycle-guarded curb_retrench — identical algorithm
 * to occbin-rs Dense mode for apples-to-apples performance & numerical parity verification.
 */

#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MAX_N 32
#define MAX_K 8
#define MAX_R 4
#define MAX_C 2
#define MAX_H 128

typedef struct {
    double a[MAX_N * MAX_N];     /* column-major */
    double b[MAX_N * MAX_N];     /* column-major */
    double c[MAX_N * MAX_N];     /* column-major */
    double neg_c[MAX_N * MAX_N]; /* column-major */
    double d[MAX_N];
    double e[MAX_N * MAX_K];     /* column-major: col j at e + j*n */
} Regime;

typedef struct {
    double w[MAX_N];
    double offset;
    int op; /* 0: lt, 1: le, 2: gt, 3: ge */
} LinCond;

typedef struct {
    LinCond bind;
    LinCond relax;
} Constraint;

typedef struct {
    char name[64];
    int n_vars;
    int n_shocks;
    int n_constraints;
    int n_regimes;
    int t_sim;
    int max_horizon;
    double p_ref[MAX_N * MAX_N]; /* col-major */
    double q_ref[MAX_N * MAX_K]; /* col-major */
    double *shocks;              /* t_sim * n_shocks row-major */
    Regime regimes[MAX_R];
    Constraint constraints[MAX_C];
} ModelFixture;

/* ---------------- Minimal JSON loader for dumped fixtures ---------------- */

static const char *skip_ws(const char *p) {
    while (*p && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t' || *p == ',' || *p == ':'))
        p++;
    return p;
}

static const char *find_key(const char *start, const char *key) {
    char pat[128];
    snprintf(pat, sizeof(pat), "\"%s\"", key);
    const char *p = strstr(start, pat);
    if (!p) {
        fprintf(stderr, "Missing JSON key: %s\n", key);
        exit(2);
    }
    p += strlen(pat);
    return skip_ws(p);
}

static const char *parse_double_array(const char *p, double *out, int count) {
    p = strchr(p, '[');
    if (!p) exit(3);
    p++;
    for (int i = 0; i < count; i++) {
        p = skip_ws(p);
        char *end = NULL;
        out[i] = strtod(p, &end);
        p = end;
    }
    p = strchr(p, ']');
    return p ? p + 1 : p;
}

static void row_to_col_major(const double *row_m, double *col_m, int nr, int nc) {
    for (int r = 0; r < nr; r++) {
        for (int c = 0; c < nc; c++) {
            col_m[c * nr + r] = row_m[r * nc + c];
        }
    }
}

static const char *parse_cond(const char *p, LinCond *cond, int n) {
    p = find_key(p, "w");
    p = parse_double_array(p, cond->w, n);
    p = find_key(p, "offset");
    char *end = NULL;
    cond->offset = strtod(p, &end);
    p = find_key(end, "op");
    if (strncmp(p, "\"lt\"", 4) == 0) cond->op = 0;
    else if (strncmp(p, "\"le\"", 4) == 0) cond->op = 1;
    else if (strncmp(p, "\"gt\"", 4) == 0) cond->op = 2;
    else cond->op = 3;
    return p + 4;
}

static void load_fixture(const char *path, ModelFixture *m) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "Failed to open fixture: %s\n", path);
        exit(1);
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *buf = (char *)malloc((size_t)sz + 1);
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) exit(1);
    buf[sz] = '\0';
    fclose(f);

    memset(m, 0, sizeof(*m));
    const char *p = find_key(buf, "name");
    if (*p == '"') {
        p++;
        int i = 0;
        while (*p && *p != '"' && i < 63) m->name[i++] = *p++;
        m->name[i] = '\0';
    }
    m->n_vars = (int)strtol(find_key(buf, "n_vars"), NULL, 10);
    m->n_shocks = (int)strtol(find_key(buf, "n_shocks"), NULL, 10);
    m->n_constraints = (int)strtol(find_key(buf, "n_constraints"), NULL, 10);
    m->n_regimes = (int)strtol(find_key(buf, "n_regimes"), NULL, 10);
    m->t_sim = (int)strtol(find_key(buf, "t_sim"), NULL, 10);
    m->max_horizon = (int)strtol(find_key(buf, "max_horizon"), NULL, 10);

    int n = m->n_vars;
    int k = m->n_shocks;
    double tmp_nn[MAX_N * MAX_N];
    double tmp_nk[MAX_N * MAX_K];

    p = find_key(buf, "p_ref");
    p = parse_double_array(p, tmp_nn, n * n);
    row_to_col_major(tmp_nn, m->p_ref, n, n);

    p = find_key(p, "q_ref");
    p = parse_double_array(p, tmp_nk, n * k);
    row_to_col_major(tmp_nk, m->q_ref, n, k);

    m->shocks = (double *)malloc((size_t)(m->t_sim * k) * sizeof(double));
    p = find_key(p, "shocks");
    p = parse_double_array(p, m->shocks, m->t_sim * k);

    p = find_key(p, "regimes");
    for (int r = 0; r < m->n_regimes; r++) {
        p = find_key(p, "a");
        p = parse_double_array(p, tmp_nn, n * n);
        row_to_col_major(tmp_nn, m->regimes[r].a, n, n);

        p = find_key(p, "b");
        p = parse_double_array(p, tmp_nn, n * n);
        row_to_col_major(tmp_nn, m->regimes[r].b, n, n);

        p = find_key(p, "c");
        p = parse_double_array(p, tmp_nn, n * n);
        row_to_col_major(tmp_nn, m->regimes[r].c, n, n);
        for (int i = 0; i < n * n; i++) m->regimes[r].neg_c[i] = -m->regimes[r].c[i];

        p = find_key(p, "d");
        p = parse_double_array(p, m->regimes[r].d, n);

        p = find_key(p, "e");
        p = parse_double_array(p, tmp_nk, n * k);
        row_to_col_major(tmp_nk, m->regimes[r].e, n, k);
    }

    p = find_key(p, "constraints");
    for (int c = 0; c < m->n_constraints; c++) {
        p = find_key(p, "bind");
        p = parse_cond(p, &m->constraints[c].bind, n);
        p = find_key(p, "relax");
        p = parse_cond(p, &m->constraints[c].relax, n);
    }

    free(buf);
}

/* ---------------- Core Dense Column-Major Linear Algebra ---------------- */

static inline void dgemm_add(double *restrict c, const double *restrict a, const double *restrict b, int n) {
    for (int j = 0; j < n; j++) {
        double *cj = c + j * n;
        const double *bj = b + j * n;
        for (int p = 0; p < n; p++) {
            double bpj = bj[p];
            if (bpj != 0.0) {
                const double *ap = a + p * n;
                for (int i = 0; i < n; i++) {
                    cj[i] += bpj * ap[i];
                }
            }
        }
    }
}

static inline void dgemv_add(double *restrict y, const double *restrict a, const double *restrict x, int nr, int nc) {
    for (int p = 0; p < nc; p++) {
        double xp = x[p];
        if (xp != 0.0) {
            const double *ap = a + p * nr;
            for (int i = 0; i < nr; i++) {
                y[i] += xp * ap[i];
            }
        }
    }
}

static inline int lu_factor(double *restrict a, int *restrict piv, int n) {
    for (int k = 0; k < n; k++) {
        double *col_k = a + k * n;
        int p = k;
        double max_val = fabs(col_k[k]);
        for (int i = k + 1; i < n; i++) {
            double v = fabs(col_k[i]);
            if (v > max_val) {
                max_val = v;
                p = i;
            }
        }
        if (max_val <= 1e-14) return -1;
        piv[k] = p;
        if (p != k) {
            for (int j = 0; j < n; j++) {
                double *col_j = a + j * n;
                double tmp = col_j[k];
                col_j[k] = col_j[p];
                col_j[p] = tmp;
            }
        }
        double inv_diag = 1.0 / col_k[k];
        for (int i = k + 1; i < n; i++) {
            col_k[i] *= inv_diag;
        }
        for (int j = k + 1; j < n; j++) {
            double *col_j = a + j * n;
            double ukj = col_j[k];
            if (ukj != 0.0) {
                for (int i = k + 1; i < n; i++) {
                    col_j[i] -= ukj * col_k[i];
                }
            }
        }
    }
    return 0;
}

static inline void lu_solve_vec(const double *restrict lu, const int *restrict piv, int n, double *restrict b) {
    for (int k = 0; k < n; k++) {
        int p = piv[k];
        if (p != k) {
            double tmp = b[k];
            b[k] = b[p];
            b[p] = tmp;
        }
    }
    for (int k = 0; k < n; k++) {
        double bk = b[k];
        if (bk != 0.0) {
            const double *lk = lu + k * n;
            for (int i = k + 1; i < n; i++) {
                b[i] -= bk * lk[i];
            }
        }
    }
    for (int k = n - 1; k >= 0; k--) {
        const double *uk = lu + k * n;
        double xk = b[k] / uk[k];
        b[k] = xk;
        if (xk != 0.0) {
            for (int i = 0; i < k; i++) {
                b[i] -= xk * uk[i];
            }
        }
    }
}

static inline void lu_solve_mat(const double *restrict lu, const int *restrict piv, int n, int nrhs, double *restrict b) {
    for (int c = 0; c < nrhs; c++) {
        lu_solve_vec(lu, piv, n, b + c * n);
    }
}

/* ---------------- OccBin Core Solver ---------------- */

static inline uint64_t fnv1a(const uint8_t *buf, int len) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int i = 0; i < len; i++) {
        h ^= (uint64_t)buf[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

static inline int cond_triggered(const LinCond *c, const double *x, int n) {
    double v = c->offset;
    for (int i = 0; i < n; i++) v += c->w[i] * x[i];
    const double tol = 1e-12;
    switch (c->op) {
        case 0: return v < -tol;
        case 1: return v <= tol;
        case 2: return v > tol;
        default: return v >= -tol;
    }
}

static inline uint8_t eval_regime(const ModelFixture *m, uint8_t cur, const double *x) {
    uint8_t next = cur;
    for (int c = 0; c < m->n_constraints; c++) {
        uint8_t mask = (uint8_t)(1u << c);
        if ((cur & mask) == 0) {
            if (cond_triggered(&m->constraints[c].bind, x, m->n_vars)) next |= mask;
        } else {
            if (cond_triggered(&m->constraints[c].relax, x, m->n_vars)) next &= (uint8_t)(~mask);
        }
    }
    return next;
}

typedef struct {
    double p_store[MAX_H][MAX_N * MAX_N];
    double d_store[MAX_H][MAX_N];
    double m_lu[MAX_N * MAX_N];
    int piv[MAX_N];
    double rhs_d[MAX_N];
    double shock_impact[MAX_N];
    double x_traj[MAX_H + 1][MAX_N];
    uint8_t r_guess[MAX_H];
    uint8_t r_next[MAX_H];
    uint64_t visited[128];
} Workspace;

static void simulate_c(
    const ModelFixture *m,
    Workspace *ws,
    double *out_states,
    uint8_t *out_regimes,
    int *out_iters,
    int *out_binding
) {
    int n = m->n_vars;
    int k = m->n_shocks;
    int H = m->max_horizon;
    int T = m->t_sim;

    double x_prev[MAX_N];
    memset(x_prev, 0, sizeof(double) * (size_t)n);
    int total_iters = 0;
    int bind_cnt = 0;

    for (int t = 0; t < T; t++) {
        const double *eps1 = m->shocks + t * k;
        if (t == 0) {
            memset(ws->r_guess, 0, (size_t)H);
        } else {
            memmove(ws->r_guess, ws->r_guess + 1, (size_t)(H - 1));
            ws->r_guess[H - 1] = 0;
        }

        int n_vis = 0;
        for (int iter = 1; iter <= 100; iter++) {
            total_iters++;
            int t_last = 0;
            for (int tau = H - 1; tau >= 0; tau--) {
                if (ws->r_guess[tau] != 0) {
                    t_last = tau + 1;
                    break;
                }
            }
            if (t_last >= H) break;
            if (n_vis < 128) ws->visited[n_vis++] = fnv1a(ws->r_guess, H);

            if (t_last == 0) {
                memset(ws->shock_impact, 0, sizeof(double) * (size_t)n);
                dgemv_add(ws->shock_impact, m->q_ref, eps1, n, k);
            } else {
                for (int tau = t_last - 1; tau >= 0; tau--) {
                    const Regime *reg = &m->regimes[ws->r_guess[tau]];
                    memcpy(ws->m_lu, reg->b, sizeof(double) * (size_t)(n * n));
                    const double *p_next = (tau + 1 == t_last) ? m->p_ref : ws->p_store[tau + 1];
                    dgemm_add(ws->m_lu, reg->a, p_next, n);
                    lu_factor(ws->m_lu, ws->piv, n);

                    memcpy(ws->p_store[tau], reg->neg_c, sizeof(double) * (size_t)(n * n));
                    lu_solve_mat(ws->m_lu, ws->piv, n, n, ws->p_store[tau]);

                    for (int i = 0; i < n; i++) ws->rhs_d[i] = -reg->d[i];
                    if (tau + 1 < t_last) {
                        const double *d_next = ws->d_store[tau + 1];
                        for (int col = 0; col < n; col++) {
                            double val = -d_next[col];
                            if (val != 0.0) {
                                const double *ac = reg->a + col * n;
                                for (int i = 0; i < n; i++) ws->rhs_d[i] += val * ac[i];
                            }
                        }
                    }
                    lu_solve_vec(ws->m_lu, ws->piv, n, ws->rhs_d);
                    memcpy(ws->d_store[tau], ws->rhs_d, sizeof(double) * (size_t)n);

                    if (tau == 0) {
                        memset(ws->shock_impact, 0, sizeof(double) * (size_t)n);
                        for (int j = 0; j < k; j++) {
                            double ej = -eps1[j];
                            if (ej != 0.0) {
                                const double *ec = reg->e + j * n;
                                for (int i = 0; i < n; i++) ws->shock_impact[i] += ej * ec[i];
                            }
                        }
                        lu_solve_vec(ws->m_lu, ws->piv, n, ws->shock_impact);
                    }
                }
            }

            /* Forward simulation & verification */
            memcpy(ws->x_traj[0], x_prev, sizeof(double) * (size_t)n);
            for (int tau = 1; tau <= H; tau++) {
                double *cur = ws->x_traj[tau];
                const double *prev = ws->x_traj[tau - 1];
                if (tau <= t_last) {
                    memcpy(cur, ws->d_store[tau - 1], sizeof(double) * (size_t)n);
                    dgemv_add(cur, ws->p_store[tau - 1], prev, n, n);
                } else {
                    memset(cur, 0, sizeof(double) * (size_t)n);
                    dgemv_add(cur, m->p_ref, prev, n, n);
                }
                if (tau == 1) {
                    for (int i = 0; i < n; i++) cur[i] += ws->shock_impact[i];
                }
                ws->r_next[tau - 1] = eval_regime(m, ws->r_guess[tau - 1], cur);
            }

            if (memcmp(ws->r_next, ws->r_guess, (size_t)H) == 0) {
                break;
            }
            uint64_t nh = fnv1a(ws->r_next, H);
            int seen = 0;
            for (int v = 0; v < n_vis; v++) {
                if (ws->visited[v] == nh) { seen = 1; break; }
            }
            if (seen) {
                int changed = 0;
                for (int tau = 0; tau < H; tau++) {
                    if (ws->r_next[tau] > ws->r_guess[tau]) {
                        ws->r_guess[tau] = ws->r_next[tau];
                        changed = 1;
                        break;
                    }
                }
                if (!changed) {
                    for (int tau = H - 1; tau >= 0; tau--) {
                        if (ws->r_guess[tau] != ws->r_next[tau]) {
                            ws->r_guess[tau] = ws->r_next[tau];
                            changed = 1;
                            break;
                        }
                    }
                }
                if (!changed) memcpy(ws->r_guess, ws->r_next, (size_t)H);
            } else {
                memcpy(ws->r_guess, ws->r_next, (size_t)H);
            }
        }

        out_regimes[t] = ws->r_guess[0];
        if (ws->r_guess[0] != 0) bind_cnt++;
        memcpy(out_states + t * n, ws->x_traj[1], sizeof(double) * (size_t)n);
        memcpy(x_prev, ws->x_traj[1], sizeof(double) * (size_t)n);
    }

    *out_iters = total_iters;
    *out_binding = bind_cnt;
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static double state_checksum(const double *states, int len) {
    double s = 0.0;
    for (int i = 0; i < len; i++) {
        double w = 1.0 + (double)(i % 17) * 0.125;
        s += states[i] * w;
    }
    return s;
}

static void run_bench_fixture(const char *fixture_path, const char *key, int n_runs, const char *comma) {
    ModelFixture m;
    load_fixture(fixture_path, &m);
    Workspace *ws = (Workspace *)calloc(1, sizeof(Workspace));
    double *out_states = (double *)calloc((size_t)(m.t_sim * m.n_vars), sizeof(double));
    uint8_t *out_regimes = (uint8_t *)calloc((size_t)m.t_sim, sizeof(uint8_t));

    int iters = 0, bind_cnt = 0;
    /* 5 warmup runs */
    for (int w = 0; w < 5; w++) {
        simulate_c(&m, ws, out_states, out_regimes, &iters, &bind_cnt);
    }

    double *runs = (double *)malloc((size_t)n_runs * sizeof(double));
    for (int r = 0; r < n_runs; r++) {
        double t0 = now_ms();
        simulate_c(&m, ws, out_states, out_regimes, &iters, &bind_cnt);
        runs[r] = now_ms() - t0;
    }
    qsort(runs, (size_t)n_runs, sizeof(double), cmp_double);
    double med = (n_runs % 2 == 1) ? runs[n_runs / 2] : 0.5 * (runs[n_runs / 2 - 1] + runs[n_runs / 2]);
    double min_ms = runs[0];
    double chk = state_checksum(out_states, m.t_sim * m.n_vars);

    printf("    \"%s\": {\n", key);
    printf("      \"c_median_ms\": %.6f,\n", med);
    printf("      \"c_min_ms\": %.6f,\n", min_ms);
    printf("      \"checksum\": %.15e,\n", chk);
    printf("      \"total_iters\": %d,\n", iters);
    printf("      \"binding_periods\": %d\n", bind_cnt);
    printf("    }%s\n", comma);

    free(runs);
    free(out_regimes);
    free(out_states);
    free(ws);
    free(m.shocks);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <fixtures_dir> [n_runs]\n", argv[0]);
        return 1;
    }
    const char *dir = argv[1];
    int n_runs = (argc >= 3) ? atoi(argv[2]) : 11;

    char p1[256], p2[256], p3[256];
    snprintf(p1, sizeof(p1), "%s/nk_zlb.json", dir);
    snprintf(p2, sizeof(p2), "%s/nk_collateral_zlb.json", dir);
    snprintf(p3, sizeof(p3), "%s/medium_scale_nk_dnwr_zlb.json", dir);

    printf("{\n");
    printf("  \"n_runs\": %d,\n", n_runs);
    printf("  \"workloads\": {\n");
    run_bench_fixture(p1, "nk_zlb_sim_200q", n_runs, ",");
    run_bench_fixture(p2, "nk_collateral_zlb_sim_200q", n_runs, ",");
    run_bench_fixture(p3, "medium_scale_20var_sim_200q", n_runs, "");
    printf("  }\n");
    printf("}\n");
    return 0;
}
