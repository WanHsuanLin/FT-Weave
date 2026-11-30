CXX      ?= c++
CXXFLAGS ?= -std=c++17 -O2 -ffp-contract=off -Wall -Wextra

all: ftweave_bench ftweave_profile

ftweave_bench: bench.cpp kernels.hpp lsap.hpp prof.hpp
	$(CXX) $(CXXFLAGS) -o $@ bench.cpp

# Same replay with section timers inside the kernels: prints, per kernel, the
# time spent in each of its sub-operations.
ftweave_profile: bench.cpp kernels.hpp lsap.hpp prof.hpp
	$(CXX) $(CXXFLAGS) -DFTW_PROFILE -o $@ bench.cpp

clean:
	rm -f ftweave_bench ftweave_profile

.PHONY: all clean
