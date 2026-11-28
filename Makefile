.PHONY: all bench cache_probe real_bench shared hbag/libhbag.so libhbag.so serial run run-all test test-c test-py install clean distclean help

CC ?= gcc

# Detect architecture and choose portable flags.
UNAME_M := $(shell uname -m)
# Android / Termux often reports aarch64
IS_AARCH64 := $(shell echo $(UNAME_M) | grep -E 'aarch64|arm64' >/dev/null && echo 1 || echo 0)

# Base optimisation flags (safe on both x86_64 and aarch64)
BASE_CFLAGS := -O3 -Wall -fPIC

# Architecture-specific extras (only on x86_64)
ifeq ($(IS_AARCH64),0)
  ARCH_CFLAGS := -march=native -mavx2 -mfma
else
  ARCH_CFLAGS := -march=native
endif

# Try OpenMP. On success _OPENMP is defined by the compiler.
OMP_CFLAGS := -fopenmp
OMP_LDFLAGS := -fopenmp

CFLAGS ?= $(BASE_CFLAGS) $(ARCH_CFLAGS) $(OMP_CFLAGS)
LDFLAGS ?= -lm $(OMP_LDFLAGS)

all: bench cache_probe hbag/libhbag.so
	@echo "[OK] bench + cache_probe + hbag/libhbag.so"

# Explicit serial build (useful on Termux when OpenMP linking fails)
serial: CFLAGS := $(BASE_CFLAGS)
serial: LDFLAGS := -lm
serial: hbag/libhbag.so
	@echo "[OK] serial libhbag.so (no OpenMP)"

bench: src/bench.c src/spmm.c src/spmm.h
	$(CC) $(CFLAGS) src/bench.c src/spmm.c -o bench $(LDFLAGS)

cache_probe: tools/cache_probe.c src/spmm.c src/spmm.h
	$(CC) $(CFLAGS) tools/cache_probe.c src/spmm.c -o cache_probe $(LDFLAGS)

real_bench: tools/real_bench.c src/spmm.c src/spmm.h
	$(CC) $(CFLAGS) tools/real_bench.c src/spmm.c -o real_bench $(LDFLAGS)

shared: hbag/libhbag.so

hbag/libhbag.so: src/spmm.c src/spmm.h
	@mkdir -p hbag
	$(CC) $(CFLAGS) -shared src/spmm.c -o hbag/libhbag.so $(LDFLAGS)
	@nm -D --defined-only hbag/libhbag.so 2>/dev/null | awk '/T (spmm_hbag|spmm_csr_std|generate_sparse)/{print "    " $$3}' || true

libhbag.so: src/spmm.c src/spmm.h
	$(CC) $(CFLAGS) -shared src/spmm.c -o libhbag.so $(LDFLAGS)

run: bench
	./bench --csv /tmp/bench_results.csv

run-all: bench
	./bench --csv /tmp/bench_results_t1.csv --threads 1
	./bench --csv /tmp/bench_results_t2.csv --threads 2
	./bench --csv /tmp/bench_results_t4.csv --threads 4
	@echo "[OK] /tmp/bench_results_t{1,2,4}.csv"

test: test-c test-py

test-c: bench
	./bench --self-test

test-py:
	PYTHONPATH=. python3 -m pytest tests/ -v

install:
	pip install -e . --no-build-isolation

clean:
	rm -f bench cache_probe real_bench libhbag.so hbag/libhbag.so out.csr out.hbag
	rm -rf hbag/__pycache__ tests/__pycache__ .pytest_cache build *.egg-info

distclean: clean
	rm -f /tmp/bench_results*.csv /tmp/repro_*.csv /tmp/big.csv /tmp/single_short.csv /tmp/out.csr /tmp/out.hbag

help:
	@echo "Targets: all bench cache_probe shared hbag/libhbag.so libhbag.so serial run run-all test test-c test-py install clean distclean help"
	@echo "  serial  - build libhbag.so without OpenMP (recommended on Termux/Android)"
