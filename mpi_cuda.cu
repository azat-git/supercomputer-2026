#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <chrono>
#include <algorithm>
#include <cuda_runtime.h>
#include <mpi.h>
#include <cstdio>
#include <cstdlib>

static void check_cuda(cudaError_t status, const char *operation)
{
    if (status == cudaSuccess) return;
    fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
    MPI_Abort(MPI_COMM_WORLD, 7);
}

#define CUDA(call) check_cuda((call), #call)

static double *device_array(size_t n)
{
    double *p = 0;
    CUDA(cudaMalloc((void **)&p, n * sizeof(double)));
    CUDA(cudaMemset(p, 0, n * sizeof(double)));
    return p;
}

struct Tile {
    int nx, ny, pitch, active_x, active_y;
    double ih1, ih2;
};

__device__ double warp_sum(double x)
{
    for (int step = 16; step > 0; step /= 2)
        x += __shfl_down_sync(0xffffffffu, x, step);
    return x;
}

template<int phase>
__global__ void cg(Tile tile, double *w, double *r, double *z, double *p,
                   double *ap, const double *q, const double *inv, double factor,
                   double *partial)
{
    double a = 0.0, b = 0.0;
    for (int index = blockIdx.x * blockDim.x + threadIdx.x;
         index < tile.active_x * tile.active_y; index += gridDim.x * blockDim.x) {
        const int k = (index / tile.active_y + 1) * tile.pitch + index % tile.active_y + 1;
        if (phase == 0) {
            z[k] = inv[k] * r[k];
            p[k] = z[k];
            a += z[k] * r[k];
        } else if (phase == 1) {
            const double v = (2.0*p[k]-p[k+tile.pitch]-p[k-tile.pitch])*tile.ih1
                           + (2.0*p[k]-p[k+1]-p[k-1])*tile.ih2 + q[k]*p[k];
            ap[k] = v;
            a += v * p[k];
            b += p[k] * p[k];
        } else if (phase == 2) {
            w[k] += factor * p[k];
            r[k] -= factor * ap[k];
            z[k] = inv[k] * r[k];
            a += z[k] * r[k];
        } else {
            p[k] = z[k] + factor * p[k];
        }
    }
    if (phase != 3) {
        a = warp_sum(a);
        b = warp_sum(b);
        if (threadIdx.x % 32 == 0) {
            const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
            partial[2*warp] = a;
            partial[2*warp+1] = b;
        }
    }
}

__global__ void reduce_partials(const double *partial, int n, double *out)
{
    double a = 0.0, b = 0.0;
    for (int i = threadIdx.x; i < n; i += 32) {
        a += partial[2*i];
        b += partial[2*i+1];
    }
    a = warp_sum(a);
    b = warp_sum(b);
    if (threadIdx.x == 0) {
        out[0] = a;
        out[1] = b;
    }
}

template<bool pack>
__global__ void halo(Tile t, double *p, double *buffer)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= 2*(t.nx+t.ny)) return;
    int index;
    if (k < t.ny) index = (pack ? 1 : 0)*t.pitch + k+1;
    else if (k < 2*t.ny) index = (pack ? t.nx : t.nx+1)*t.pitch + k-t.ny+1;
    else if (k < 2*t.ny+t.nx) index = (k-2*t.ny+1)*t.pitch + (pack ? 1 : 0);
    else index = (k-2*t.ny-t.nx+1)*t.pitch + (pack ? t.ny : t.ny+1);
    if (pack) buffer[k] = p[index];
    else p[index] = buffer[k];
}

static void sync_gpu()
{
    CUDA(cudaGetLastError());
    CUDA(cudaDeviceSynchronize());
}


static const double A1 = -1.0, B1 = 1.0;
static const double A2 = 0.0, B2 = 1.0;

static double wall_time() { return MPI_Wtime(); }

static double host_time()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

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

int main(int argc, char **argv)
{
    const double program_start = host_time();
    MPI_Init(&argc, &argv);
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
    MPI_Comm local;
    MPI_Comm_split_type(cart, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &local);
    int local_rank, local_size, devices;
    MPI_Comm_rank(local, &local_rank);
    MPI_Comm_size(local, &local_size);
    CUDA(cudaGetDeviceCount(&devices));
    if (local_size > devices) {
        fprintf(stderr, "Expected one visible GPU per local MPI rank (%d ranks, %d GPUs)\n", local_size, devices);
        MPI_Abort(cart, 8);
    }
    CUDA(cudaSetDevice(local_rank));
    MPI_Comm_free(&local);
    const Tile tile = {nx, ny, NY, std::min(nx, M-sx), std::min(ny, N-sy), ih1, ih2};
    const int blocks = std::min(512, std::max(1, (tile.active_x*tile.active_y+127)/128));
    const int warps = blocks*4;
    const int border = 2*(nx+ny);
    const size_t bytes = SZ * sizeof(double);
    const size_t border_bytes = border * sizeof(double);
    double *w = device_array(SZ), *r_gpu = device_array(SZ), *z = device_array(SZ);
    double *p = device_array(SZ), *ap = device_array(SZ), *q = device_array(SZ);
    double *inv = device_array(SZ), *partial = device_array(2*warps), *scalars = device_array(2);
    double *border_gpu = device_array(border);
    std::vector<double> r(SZ), Q(SZ), Dinv(SZ);
    double *send, *recv;
    CUDA(cudaMallocHost((void **)&send, border_bytes));
    CUDA(cudaMallocHost((void **)&recv, border_bytes));
    std::fill(recv, recv+border, 0.0);
    double h2d = 0, d2h = 0, comm = 0, start_kernel = 0, stencil = 0;
    double update = 0, direction = 0, reduction = 0, pack = 0;
    double tick = wall_time();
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

    const double setup_coefficients = wall_time()-tick;
    tick = wall_time();
    CUDA(cudaMemcpy(r_gpu, &r[0], bytes, cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(q, &Q[0], bytes, cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(inv, &Dinv[0], bytes, cudaMemcpyHostToDevice));
    h2d += wall_time()-tick;
    std::vector<double>().swap(r);
    std::vector<double>().swap(Q);
    std::vector<double>().swap(Dinv);
    const double init_time = host_time()-program_start;
    MPI_Barrier(cart);
    const double t0 = wall_time();

    auto sums = [&](double *values, int count) {
        double t = wall_time();
        reduce_partials<<<1, 32>>>(partial, warps, scalars);
        sync_gpu();
        reduction += wall_time()-t;
        t = wall_time();
        CUDA(cudaMemcpy(values, scalars, count*sizeof(double), cudaMemcpyDeviceToHost));
        d2h += wall_time()-t;
        t = wall_time();
        MPI_Allreduce(MPI_IN_PLACE, values, count, MPI_DOUBLE, MPI_SUM, cart);
        comm += wall_time()-t;
        for (int i=0; i<count; ++i) values[i] *= cell;
    };

    tick = wall_time();
    cg<0><<<blocks, 128>>>(tile,w,r_gpu,z,p,ap,q,inv,0,partial);
    sync_gpu();
    start_kernel += wall_time()-tick;
    double zr;
    sums(&zr, 1);

    const long max_iter = (long)(M-1)*(N-1);
    long iter = 0;
    double diff = 0;
    while (iter < max_iter) {
        if (size > 1) {
            tick = wall_time();
            halo<true><<<(border+127)/128, 128>>>(tile,p,border_gpu);
            sync_gpu();
            pack += wall_time()-tick;
            tick = wall_time();
            CUDA(cudaMemcpy(send,border_gpu,border_bytes,cudaMemcpyDeviceToHost));
            d2h += wall_time()-tick;
            tick = wall_time();
            MPI_Sendrecv(send,ny,MPI_DOUBLE,left,0,recv+ny,ny,MPI_DOUBLE,right,0,cart,MPI_STATUS_IGNORE);
            MPI_Sendrecv(send+ny,ny,MPI_DOUBLE,right,1,recv,ny,MPI_DOUBLE,left,1,cart,MPI_STATUS_IGNORE);
            MPI_Sendrecv(send+2*ny,nx,MPI_DOUBLE,down,2,recv+2*ny+nx,nx,MPI_DOUBLE,up,2,cart,MPI_STATUS_IGNORE);
            MPI_Sendrecv(send+2*ny+nx,nx,MPI_DOUBLE,up,3,recv+2*ny,nx,MPI_DOUBLE,down,3,cart,MPI_STATUS_IGNORE);
            comm += wall_time()-tick;
            tick = wall_time();
            CUDA(cudaMemcpy(border_gpu,recv,border_bytes,cudaMemcpyHostToDevice));
            h2d += wall_time()-tick;
            tick = wall_time();
            halo<false><<<(border+127)/128, 128>>>(tile,p,border_gpu);
            sync_gpu();
            pack += wall_time()-tick;
        }
        tick = wall_time();
        cg<1><<<blocks, 128>>>(tile,w,r_gpu,z,p,ap,q,inv,0,partial);
        sync_gpu();
        stencil += wall_time()-tick;
        double products[2];
        sums(products, 2);
        if (products[0] <= 0.0) break;
        const double alpha = zr/products[0];
        ++iter;
        diff = fabs(alpha)*sqrt(products[1]);
        tick = wall_time();
        cg<2><<<blocks, 128>>>(tile,w,r_gpu,z,p,ap,q,inv,alpha,partial);
        sync_gpu();
        update += wall_time()-tick;
        if (diff < delta) break;
        double zr_new;
        sums(&zr_new, 1);
        tick = wall_time();
        cg<3><<<blocks, 128>>>(tile,w,r_gpu,z,p,ap,q,inv,zr_new/zr,partial);
        sync_gpu();
        direction += wall_time()-tick;
        zr = zr_new;
    }
    const double elapsed = wall_time()-t0;
    const double finish_start = host_time();
    double local_norm = 0.0, norm_global = 0.0;
    std::vector<double> local_w(SZ);
    tick = wall_time();
    CUDA(cudaMemcpy(&local_w[0],w,bytes,cudaMemcpyDeviceToHost));
    d2h += wall_time()-tick;
    for (int i=1;i<=tile.active_x;++i)
        for (int j=1;j<=tile.active_y;++j) {
            const double val=local_w[i*NY+j];
            local_norm += val*val;
        }
    tick = wall_time();
    MPI_Reduce(&local_norm,&norm_global,1,MPI_DOUBLE,MPI_SUM,0,cart);
    comm += wall_time()-tick;
    double max_time;
    MPI_Reduce(&elapsed,&max_time,1,MPI_DOUBLE,MPI_MAX,0,cart);
    if (sol_file) {
    std::vector<double> full((M+1)*(N+1),0.0), total;
    for(int i=1;i<=nx;++i) for(int j=1;j<=ny;++j) full[(sx+i-1)*(N+1)+sy+j-1]=local_w[i*NY+j];
    if(!rank) total.resize(full.size());
    tick = wall_time();
    MPI_Reduce(&full[0],rank==0?&total[0]:0,full.size(),MPI_DOUBLE,MPI_SUM,0,cart);
    comm += wall_time()-tick;
    if(!rank) {
        for(int i=0;i<=M;++i) {total[i*(N+1)]=v0(A1+i*h1,A2); total[i*(N+1)+N]=v0(A1+i*h1,B2);}
        for(int j=0;j<=N;++j) {total[j]=v0(A1,A2+j*h2);total[M*(N+1)+j]=v0(B1,A2+j*h2);}
        if(sol_file) {
            FILE *f=fopen(sol_file,"w"); if(!f) MPI_Abort(cart,4);
            for(int i=0;i<=M;++i) {for(int j=0;j<=N;++j) fprintf(f,"%.10f %.10f %.17g\n",A1+i*h1,A2+j*h2,total[i*(N+1)+j]);fprintf(f,"\n");} fclose(f);
        }
    }
    }

    double *allocations[] = {w,r_gpu,z,p,ap,q,inv,partial,scalars,border_gpu};
    for (size_t i=0;i<sizeof(allocations)/sizeof(*allocations);++i) CUDA(cudaFree(allocations[i]));
    CUDA(cudaFreeHost(send));
    CUDA(cudaFreeHost(recv));
    const double finish_time = host_time()-finish_start;
    const double total_time = host_time()-program_start;
    const double metrics[] = {init_time,finish_time,total_time,setup_coefficients,h2d,d2h,comm,
                              start_kernel,stencil,update,direction,reduction,pack};
    double maximum[13];
    MPI_Reduce(metrics,maximum,13,MPI_DOUBLE,MPI_MAX,0,cart);
    MPI_Comm_free(&cart);
    MPI_Finalize();
    if (rank == 0) {
        printf("RESULT kind=cuda processes=%d gpus=%d M=%d N=%d iters=%ld time=%.6f total=%.6f norm=%.12e last_update=%.12e\n",
               size,size,M,N,iter,max_time,maximum[2],sqrt(norm_global*cell),diff);
        printf("TIMING init=%.6f finish=%.6f coefficients=%.6f h2d=%.6f d2h=%.6f mpi=%.6f initial_kernel=%.6f stencil=%.6f update=%.6f direction=%.6f reduce=%.6f halo_gpu=%.6f\n",
               maximum[0],maximum[1],maximum[3],maximum[4],maximum[5],maximum[6],
               maximum[7],maximum[8],maximum[9],maximum[10],maximum[11],maximum[12]);
    }
    return iter > 0 && diff < delta ? 0 : 5;
}
