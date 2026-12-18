CXX = g++
MPICXX = mpic++
CXXFLAGS = -O3 -std=c++11 -DOMPI_SKIP_MPICXX
all: seq omp mpi hybrid
seq: seq.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<
omp: omp.cpp
	$(CXX) $(CXXFLAGS) -fopenmp -o $@ $<
mpi: mpi.cpp
	$(MPICXX) $(CXXFLAGS) -o $@ $<
hybrid: hybrid.cpp
	$(MPICXX) $(CXXFLAGS) -fopenmp -o $@ $<
