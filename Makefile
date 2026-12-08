# Build the benchmarks this host can compile and run.

CC ?= gcc
CFLAGS_BASE = -O3 -Wall -Wextra
CFLAGS_MATH = -lm
LDFLAGS =

UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)

ifeq ($(UNAME_S),Darwin)
OPENCL_LDLIBS := -framework OpenCL
else
OPENCL_LDLIBS := -lOpenCL
endif

# Compile $(1) with $(2). Echo 1 only when the binary also runs.
define probe_run
$(shell tmp=$$(mktemp); \
	if $(CC) $(2) -o "$$tmp" $(1) >/dev/null 2>&1 && "$$tmp" >/dev/null 2>&1; then \
		echo 1; \
	else \
		echo 0; \
	fi; \
	rm -f "$$tmp")
endef

define probe_compile
$(shell tmp=$$(mktemp); \
	if $(CC) $(2) -o "$$tmp" $(1) >/dev/null 2>&1; then echo 1; else echo 0; fi; \
	rm -f "$$tmp")
endef

HAS_OPENMP := $(call probe_run,src/probes/openmp_probe.c,-O2 -fopenmp)
HAS_NATIVE := $(call probe_compile,src/probes/native_probe.c,-O2 -march=native)

ifeq ($(filter x86_64 amd64,$(UNAME_M)),)
HAS_AVX_FMA := 0
else
HAS_AVX_FMA := $(call probe_run,src/probes/avx_fma_probe.c,-O2 -mavx2 -mfma)
endif

HAS_OPENCL := $(call probe_run,src/probes/opencl_probe.c,-O2 $(OPENCL_LDLIBS))

CFLAGS = $(CFLAGS_BASE)
ifeq ($(HAS_NATIVE),1)
CFLAGS += -march=native
endif
ifeq ($(HAS_OPENMP),1)
CFLAGS += -fopenmp
LDFLAGS += -fopenmp
endif
ifeq ($(HAS_AVX_FMA),1)
CFLAGS += -mavx2 -mfma
endif

TARGETS = basic_benchmark
ifeq ($(HAS_OPENMP),1)
ifeq ($(HAS_AVX_FMA),1)
TARGETS += vectorized_benchmark
endif
endif
ifeq ($(HAS_OPENCL),1)
TARGETS += gpu_benchmark
endif

comma := ,

.PHONY: all clean info install-deps help capabilities.json

all: info capabilities.json $(TARGETS)
	@echo ""
	@echo "Build complete. Available benchmarks:"
	@for target in $(TARGETS); do echo "  - $$target"; done
	@echo ""
	@echo "Run 'python3 benchmark_runner.py' to execute benchmarks"

info:
	@echo "=== Build Configuration ==="
	@echo "Compiler: $(CC)"
	@echo "Arch: $(UNAME_M)"
	@echo "OpenMP support: $(if $(filter 1,$(HAS_OPENMP)),available,not available)"
	@echo "AVX2/FMA runnable: $(if $(filter 1,$(HAS_AVX_FMA)),available,not available)"
	@echo "OpenCL runnable: $(if $(filter 1,$(HAS_OPENCL)),available,not available)"
	@echo "Native arch: $(if $(filter 1,$(HAS_NATIVE)),available,not available)"
	@echo "CFLAGS: $(CFLAGS)"
	@echo ""

capabilities.json:
	@printf '%s\n' \
		'{' \
		'  "cc": "$(CC)",' \
		'  "openmp": $(HAS_OPENMP),' \
		'  "avx2": $(HAS_AVX_FMA),' \
		'  "fma": $(HAS_AVX_FMA),' \
		'  "opencl": $(HAS_OPENCL),' \
		'  "native": $(HAS_NATIVE),' \
		'  "arch": "$(UNAME_M)",' \
		'  "targets": [$(foreach target,$(TARGETS),"$(target)"$(if $(filter-out $(lastword $(TARGETS)),$(target)),$(comma)))]' \
		'}' > $@

basic_benchmark: src/flops_benchmark.c src/bench.h
	$(CC) $(CFLAGS) -fno-tree-vectorize -o $@ src/flops_benchmark.c $(CFLAGS_MATH)

vectorized_benchmark: src/vectorized_benchmark.c src/bench.h
	$(CC) $(CFLAGS) -o $@ src/vectorized_benchmark.c $(CFLAGS_MATH) $(LDFLAGS)

gpu_benchmark: src/gpu_benchmark.c src/bench.h
	$(CC) $(CFLAGS_BASE) -o $@ src/gpu_benchmark.c $(OPENCL_LDLIBS) $(CFLAGS_MATH)

install-deps:
	@echo "No extra Python packages are required."
	@echo "python3 benchmark_runner.py draws the tables with the standard library."

clean:
	rm -f basic_benchmark vectorized_benchmark gpu_benchmark capabilities.json

help:
	@echo "Available targets:"
	@echo "  all            - Build every benchmark this host can run"
	@echo "  info           - Show build configuration"
	@echo "  capabilities.json - Write the feature probe results"
	@echo "  install-deps   - Confirm that no extra Python packages are required"
	@echo "  clean          - Remove built files"
	@echo "  help           - Show this help"
