CXX      ?= c++
CXXFLAGS ?= -std=c++17 -O2 -ffp-contract=off -Wall -Wextra

ftweave_bench: bench.cpp kernels.hpp lsap.hpp
	$(CXX) $(CXXFLAGS) -o $@ bench.cpp

clean:
	rm -f ftweave_bench

.PHONY: clean
