ARCH = sm_60
HOST_COMP = mpicc
NVCC = nvcc
NVCCFLAGS = -O3 -std=c++11 -DOMPI_SKIP_MPICXX

mpi_cuda: mpi_cuda.cu
	$(NVCC) $(NVCCFLAGS) -arch=$(ARCH) -ccbin=$(HOST_COMP) -o $@ $< -lstdc++ -lm
