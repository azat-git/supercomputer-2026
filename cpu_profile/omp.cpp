#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <omp.h>

static const double A1 = -1.0, B1 = 1.0;
static const double A2 = 0.0, B2 = 1.0;

static double wall_time() { return omp_get_wtime(); }

static double v0(double x, double y) { return sin(x + y); }

static double circ_int(double lo, double hi)
{
    lo = std::max(-1.0, std::min(1.0, lo));
    hi = std::max(-1.0, std::min(1.0, hi));
    double Flo = 0.5 * (lo * sqrt(1.0 - lo * lo) + asin(lo));
    double Fhi = 0.5 * (hi * sqrt(1.0 - hi * hi) + asin(hi));
    return Fhi - Flo;
}

static double area_in_D(double a, double b, double c, double d)
{
    c = std::max(c, 0.0);
    if (d <= c || c >= 1.0)
        return 0.0;
    double xc = sqrt(1.0 - c * c);
    double xd = d < 1.0 ? sqrt(1.0 - d * d) : 0.0;
    double s = 0.0, lo, hi;

    lo = std::max(a, -xd); hi = std::min(b, xd);
    if (hi > lo) s += (d - c) * (hi - lo);
    lo = std::max(a, -xc); hi = std::min(b, -xd);
    if (hi > lo) s += circ_int(lo, hi) - c * (hi - lo);
    lo = std::max(a, xd); hi = std::min(b, xc);
    if (hi > lo) s += circ_int(lo, hi) - c * (hi - lo);
    return s;
}

static double profile_clock()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char **argv)
{
    const double program_start = profile_clock();
    if (argc < 3) {
        fprintf(stderr, "usage: %s M N [delta] [solution_file]\n", argv[0]);
        return 1;
    }
    const int M = atoi(argv[1]);
    const int N = atoi(argv[2]);
    const double delta = argc > 3 ? atof(argv[3]) : 1e-8;
    const char *sol_file = argc > 4 ? argv[4] : 0;

    const double h1 = (B1 - A1) / M, h2 = (B2 - A2) / N;
    const double h = std::max(h1, h2);
    const double eps = h * h;
    const double ih1 = 1.0 / (h1 * h1), ih2 = 1.0 / (h2 * h2);
    const double cell = h1 * h2;
    const int NY = N + 1;
    const size_t SZ = (size_t)(M + 1) * NY;

    std::vector<double> w(SZ, 0.0), r(SZ, 0.0), z(SZ, 0.0), p(SZ, 0.0), Ap(SZ, 0.0);
    std::vector<double> Q(SZ, 0.0), Dinv(SZ, 0.0);

    double t0 = wall_time();
    double init_time=0, coefficients=0, initial=0, stencil=0, update=0, direction=0, communication=0;

    const double before_coefficients = profile_clock();
#pragma omp parallel for schedule(static)
    for (int i = 1; i < M; ++i)
        for (int j = 1; j < N; ++j) {
            const int k = i * NY + j;
            const double x = A1 + i * h1, y = A2 + j * h2;
            double S = area_in_D(x - 0.5 * h1, x + 0.5 * h1, y - 0.5 * h2, y + 0.5 * h2);
            if (S > cell * (1.0 - 1e-12)) S = cell;
            const double F = S / cell;
            const double q = (cell - S) / cell / (eps * eps);
            double b = F + q * v0(x, y);
            if (i == 1)     b += v0(A1, y) * ih1;
            if (i == M - 1) b += v0(B1, y) * ih1;
            if (j == 1)     b += v0(x, A2) * ih2;
            if (j == N - 1) b += v0(x, B2) * ih2;
            Q[k] = q;
            Dinv[k] = 1.0 / (2.0 * ih1 + 2.0 * ih2 + q);
            r[k] = b;
        }
    coefficients += profile_clock()-before_coefficients;
    init_time = profile_clock()-program_start;
    t0 = wall_time();

    double zr = 0.0;
    const double before_initial = profile_clock();
#pragma omp parallel for schedule(static) reduction(+:zr)
    for (int i = 1; i < M; ++i)
        for (int j = 1; j < N; ++j) {
            const int k = i * NY + j;
            z[k] = Dinv[k] * r[k];
            p[k] = z[k];
            zr += z[k] * r[k];
        }
    initial += profile_clock()-before_initial;
    zr *= cell;

    const long max_iter = (long)(M - 1) * (N - 1);
    long iter = 0;
    double diff = 0.0;
    while (iter < max_iter) {
        double App = 0.0, pp = 0.0;
    const double before_stencil = profile_clock();
#pragma omp parallel for schedule(static) reduction(+:App,pp)
        for (int i = 1; i < M; ++i)
            for (int j = 1; j < N; ++j) {
                const int k = i * NY + j;
                const double v = (2.0 * p[k] - p[k + NY] - p[k - NY]) * ih1
                               + (2.0 * p[k] - p[k + 1] - p[k - 1]) * ih2
                               + Q[k] * p[k];
                Ap[k] = v;
                App += v * p[k];
                pp += p[k] * p[k];
            }
    stencil += profile_clock()-before_stencil;
        App *= cell;
        pp *= cell;
        if (App <= 0.0)
            break;

        const double alpha = zr / App;
        ++iter;

        double zr_new = 0.0;
    const double before_update = profile_clock();
#pragma omp parallel for schedule(static) reduction(+:zr_new)
        for (int i = 1; i < M; ++i)
            for (int j = 1; j < N; ++j) {
                const int k = i * NY + j;
                w[k] += alpha * p[k];
                r[k] -= alpha * Ap[k];
                z[k] = Dinv[k] * r[k];
                zr_new += z[k] * r[k];
            }
    update += profile_clock()-before_update;
        zr_new *= cell;

        diff = fabs(alpha) * sqrt(pp);
        if (diff < delta)
            break;

        const double beta = zr_new / zr;
        zr = zr_new;
    const double before_direction = profile_clock();
#pragma omp parallel for schedule(static)
        for (int i = 1; i < M; ++i)
            for (int j = 1; j < N; ++j) {
                const int k = i * NY + j;
                p[k] = z[k] + beta * p[k];
            }
    direction += profile_clock()-before_direction;
    }

    double t1 = wall_time();
    const double finish_start = profile_clock();

    for (int i = 0; i <= M; ++i) {
        w[i * NY + 0] = v0(A1 + i * h1, A2);
        w[i * NY + N] = v0(A1 + i * h1, B2);
    }
    for (int j = 0; j <= N; ++j) {
        w[0 * NY + j] = v0(A1, A2 + j * h2);
        w[M * NY + j] = v0(B1, A2 + j * h2);
    }

    double wnorm = 0.0;
    for (int i = 1; i < M; ++i)
        for (int j = 1; j < N; ++j)
            wnorm += w[i * NY + j] * w[i * NY + j];
    wnorm = sqrt(wnorm * cell);

    const int nthreads = omp_get_max_threads();
    printf("Variant 9 (half-disk), OpenMP\n");
    printf("Threads           = %d\n", nthreads);
    printf("Grid M x N        = %d x %d\n", M, N);
    printf("delta             = %g\n", delta);
    printf("Iterations        = %ld\n", iter);
    printf("Last ||dw||_E     = %.3e\n", diff);
    printf("Time (s)          = %.6f\n", t1 - t0);
    printf("||w||_E           = %.10f\n", wnorm);
    printf("w(0, 0.5)         = %.10f\n", w[(M / 2) * NY + N / 2]);
    printf("RESULT kind=omp threads=%d M=%d N=%d iters=%ld time=%.6f\n", nthreads, M, N, iter, t1 - t0);

    if (sol_file) {
        FILE *f = fopen(sol_file, "w");
        if (f) {
            for (int i = 0; i <= M; ++i) {
                for (int j = 0; j <= N; ++j)
                    fprintf(f, "%.6f %.6f %.10f\n", A1 + i * h1, A2 + j * h2, w[i * NY + j]);
                fprintf(f, "\n");
            }
            fclose(f);
        }
    }
    const double finish = profile_clock()-finish_start;
    const double total = profile_clock()-program_start;
    printf("TIMING init=%.6f finish=%.6f total=%.6f coefficients=%.6f initial_kernel=%.6f stencil=%.6f update=%.6f direction=%.6f mpi=%.6f h2d=0 d2h=0\n",
           init_time,finish,total,coefficients,initial,stencil,update,direction,communication);
    return iter > 0 && diff < delta ? 0 : 5;
}
