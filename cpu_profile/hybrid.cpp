#include <chrono>
#include <omp.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <mpi.h>

static const double A1 = -1.0, B1 = 1.0;
static const double A2 = 0.0, B2 = 1.0;

static double wall_time() { return MPI_Wtime(); }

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
    int provided = MPI_THREAD_SINGLE;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    if (provided < MPI_THREAD_FUNNELED) {
        fprintf(stderr, "MPI_THREAD_FUNNELED is unavailable\n");
        MPI_Abort(MPI_COMM_WORLD, 6);
    }
    omp_set_dynamic(0);
    int threads = 0;
#pragma omp parallel
    {
#pragma omp single
        threads = omp_get_num_threads();
    }
    int rank, size; MPI_Comm_rank(MPI_COMM_WORLD, &rank); MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (argc < 3) {
        fprintf(stderr, "usage: %s M N [delta] [solution_file]\n", argv[0]);
        MPI_Abort(MPI_COMM_WORLD, 1);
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
    if (M < 3 || N < 3 || !(delta > 0)) MPI_Abort(MPI_COMM_WORLD, 2);
    int px=0, py=0; double best=1e100;
    for(int x=1;x<=size;++x) if(size%x==0) {
        int y=size/x, ax=M/x, bx=(M-1)/x+1, ay=N/y, by=(N-1)/y+1;
        if(ax<1 || ay<1 || 2*ax<by || bx>2*ay) continue;
        double score=fabs(log(double(M)*y/(double(N)*x)));
        if(score<best) {best=score;px=x;py=y;}
    }
    if(!px) {if(!rank) fprintf(stderr,"No admissible domain decomposition\n"); MPI_Abort(MPI_COMM_WORLD,3);}
    int dims[2]={px,py}, periods[2]={0,0}, coords[2]; MPI_Comm cart;
    MPI_Cart_create(MPI_COMM_WORLD,2,dims,periods,0,&cart); MPI_Cart_coords(cart,rank,2,coords);
    int nx=M/px+(coords[0]<M%px), ny=N/py+(coords[1]<N%py);
    int sx=1+coords[0]*(M/px)+std::min(coords[0],M%px);
    int sy=1+coords[1]*(N/py)+std::min(coords[1],N%py);
    int left,right,down,up; MPI_Cart_shift(cart,0,1,&left,&right); MPI_Cart_shift(cart,1,1,&down,&up);
    const int NY=ny+2; const size_t SZ=size_t(nx+2)*NY;
    MPI_Datatype column; MPI_Type_vector(nx,1,NY,MPI_DOUBLE,&column); MPI_Type_commit(&column);
    std::vector<double> w(SZ, 0.0), r(SZ, 0.0), z(SZ, 0.0), p(SZ, 0.0), Ap(SZ, 0.0);
    std::vector<double> Q(SZ, 0.0), Dinv(SZ, 0.0);

    MPI_Barrier(cart);
    double t0 = wall_time();
    double init_time=0, coefficients=0, initial=0, stencil=0, update=0, direction=0, communication=0;

    const double before_coefficients = profile_clock();
#pragma omp parallel for schedule(static)
    for (int i = 1; i <= nx; ++i)
        for (int j = 1; j <= ny; ++j) {
            if(sx+i-1>=M || sy+j-1>=N) continue;
            const int k = i * NY + j;
            const int gi=sx+i-1, gj=sy+j-1;
            const double x = A1 + gi * h1, y = A2 + gj * h2;
            double S = area_in_D(x - 0.5 * h1, x + 0.5 * h1, y - 0.5 * h2, y + 0.5 * h2);
            if (S > cell * (1.0 - 1e-12)) S = cell;
            const double F = S / cell;
            const double q = (cell - S) / cell / (eps * eps);
            double b = F + q * v0(x, y);
            if (gi == 1)     b += v0(A1, y) * ih1;
            if (gi == M - 1) b += v0(B1, y) * ih1;
            if (gj == 1)     b += v0(x, A2) * ih2;
            if (gj == N - 1) b += v0(x, B2) * ih2;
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
    for (int i = 1; i <= nx; ++i)
        for (int j = 1; j <= ny; ++j) {
            if(sx+i-1>=M || sy+j-1>=N) continue;
            const int k = i * NY + j;
            z[k] = Dinv[k] * r[k];
            p[k] = z[k];
            zr += z[k] * r[k];
        }
    initial += profile_clock()-before_initial;
    { const double before_mpi = profile_clock();
    MPI_Allreduce(MPI_IN_PLACE,&zr,1,MPI_DOUBLE,MPI_SUM,cart);
    communication += profile_clock()-before_mpi; }
    zr *= cell;

    const long max_iter = (long)(M - 1) * (N - 1);
    long iter = 0;
    double diff = 0.0;
    while (iter < max_iter) {
    { const double before_mpi = profile_clock();
        MPI_Sendrecv(&p[NY+1],ny,MPI_DOUBLE,left,0,&p[(nx+1)*NY+1],ny,MPI_DOUBLE,right,0,cart,MPI_STATUS_IGNORE);
    communication += profile_clock()-before_mpi; }
    { const double before_mpi = profile_clock();
        MPI_Sendrecv(&p[nx*NY+1],ny,MPI_DOUBLE,right,1,&p[1],ny,MPI_DOUBLE,left,1,cart,MPI_STATUS_IGNORE);
    communication += profile_clock()-before_mpi; }
    { const double before_mpi = profile_clock();
        MPI_Sendrecv(&p[NY+1],1,column,down,2,&p[NY+ny+1],1,column,up,2,cart,MPI_STATUS_IGNORE);
    communication += profile_clock()-before_mpi; }
    { const double before_mpi = profile_clock();
        MPI_Sendrecv(&p[NY+ny],1,column,up,3,&p[NY],1,column,down,3,cart,MPI_STATUS_IGNORE);
    communication += profile_clock()-before_mpi; }
        double App = 0.0, pp = 0.0;
    const double before_stencil = profile_clock();
#pragma omp parallel for schedule(static) reduction(+:App,pp)
        for (int i = 1; i <= nx; ++i)
            for (int j = 1; j <= ny; ++j) {
                if(sx+i-1>=M || sy+j-1>=N) continue;
            const int k = i * NY + j;
                const double v = (2.0 * p[k] - p[k + NY] - p[k - NY]) * ih1
                               + (2.0 * p[k] - p[k + 1] - p[k - 1]) * ih2
                               + Q[k] * p[k];
                Ap[k] = v;
                App += v * p[k];
                pp += p[k] * p[k];
            }
    stencil += profile_clock()-before_stencil;
    { const double before_mpi = profile_clock();
        double sums[2]={App,pp}; MPI_Allreduce(MPI_IN_PLACE,sums,2,MPI_DOUBLE,MPI_SUM,cart); App=sums[0]; pp=sums[1];
    communication += profile_clock()-before_mpi; }
        App *= cell;
        pp *= cell;
        if (App <= 0.0)
            break;

        const double alpha = zr / App;
        ++iter;

        double zr_new = 0.0;
    const double before_update = profile_clock();
#pragma omp parallel for schedule(static) reduction(+:zr_new)
        for (int i = 1; i <= nx; ++i)
            for (int j = 1; j <= ny; ++j) {
                if(sx+i-1>=M || sy+j-1>=N) continue;
            const int k = i * NY + j;
                w[k] += alpha * p[k];
                r[k] -= alpha * Ap[k];
                z[k] = Dinv[k] * r[k];
                zr_new += z[k] * r[k];
            }
    update += profile_clock()-before_update;
    { const double before_mpi = profile_clock();
        MPI_Allreduce(MPI_IN_PLACE,&zr_new,1,MPI_DOUBLE,MPI_SUM,cart);
    communication += profile_clock()-before_mpi; }
        zr_new *= cell;

        diff = fabs(alpha) * sqrt(pp);
        if (diff < delta)
            break;

        const double beta = zr_new / zr;
        zr = zr_new;
    const double before_direction = profile_clock();
#pragma omp parallel for schedule(static)
        for (int i = 1; i <= nx; ++i)
            for (int j = 1; j <= ny; ++j) {
                if(sx+i-1>=M || sy+j-1>=N) continue;
            const int k = i * NY + j;
                p[k] = z[k] + beta * p[k];
            }
    direction += profile_clock()-before_direction;
    }

    double elapsed=wall_time()-t0, max_time;
    MPI_Reduce(&elapsed,&max_time,1,MPI_DOUBLE,MPI_MAX,0,cart);
    const double finish_start = profile_clock();
    double local_norm = 0, norm_global = 0;
    for (int i=1;i<=nx;++i)
        for (int j=1;j<=ny;++j)
            local_norm += w[i*NY+j]*w[i*NY+j];
    const double before_norm = profile_clock();
    MPI_Reduce(&local_norm,&norm_global,1,MPI_DOUBLE,MPI_SUM,0,cart);
    communication += profile_clock()-before_norm;
    if (sol_file) {
    std::vector<double> full((M+1)*(N+1),0.0), total;
    for(int i=1;i<=nx;++i) for(int j=1;j<=ny;++j) full[(sx+i-1)*(N+1)+sy+j-1]=w[i*NY+j];
    if(!rank) total.resize(full.size());
    MPI_Reduce(&full[0],rank==0?&total[0]:0,full.size(),MPI_DOUBLE,MPI_SUM,0,cart);
    if(!rank) {
        for(int i=0;i<=M;++i) {total[i*(N+1)]=v0(A1+i*h1,A2); total[i*(N+1)+N]=v0(A1+i*h1,B2);}
        for(int j=0;j<=N;++j) {total[j]=v0(A1,A2+j*h2);total[M*(N+1)+j]=v0(B1,A2+j*h2);}
        if(sol_file) {
            FILE *f=fopen(sol_file,"w"); if(!f) MPI_Abort(cart,4);
            for(int i=0;i<=M;++i) {for(int j=0;j<=N;++j) fprintf(f,"%.10f %.10f %.17g\n",A1+i*h1,A2+j*h2,total[i*(N+1)+j]);fprintf(f,"\n");} fclose(f);
        }
    }
    }
    MPI_Type_free(&column);
    const double finish = profile_clock()-finish_start;
    const double total = profile_clock()-program_start;
    const double profile[] = {init_time,finish,total,coefficients,initial,stencil,update,direction,communication};
    double max_profile[9];
    MPI_Reduce(profile,max_profile,9,MPI_DOUBLE,MPI_MAX,0,cart);
    if (!rank) {
        printf("MPI processes=%d decomposition=%dx%d delta=%g last_update=%.12e norm=%.12e\n",size,px,py,delta,diff,sqrt(norm_global*cell));
        printf("RESULT kind=hybrid processes=%d threads=%d M=%d N=%d iters=%ld time=%.6f\n",size,threads,M,N,iter,max_time);
        printf("TIMING init=%.6f finish=%.6f total=%.6f coefficients=%.6f initial_kernel=%.6f stencil=%.6f update=%.6f direction=%.6f mpi=%.6f h2d=0 d2h=0\n",
               max_profile[0],max_profile[1],max_profile[2],max_profile[3],max_profile[4],max_profile[5],max_profile[6],max_profile[7],max_profile[8]);
    }
    MPI_Comm_free(&cart);
    MPI_Finalize();
    return iter > 0 && diff < delta ? 0 : 5;
}
