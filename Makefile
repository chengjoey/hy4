# Makefile for hy4.
#
# Targets select a *hardware* backend, never a model (there is only one
# model, Hy4). The project targets exactly one real machine
# (docs/HARDWARE.md): a single Tesla T4, sm_75, CUDA 12.2. Do not add
# Metal/ROCm/multi-arch targets until the target hardware changes.
#
# Layout (see README.md): public API in include/, sources by function in
# src/<area>/, objects in build/, binaries at the repository root.

CC ?= gcc
CFLAGS ?= -O2 -g -Wall -Wextra -std=c11 -D_GNU_SOURCE
LDLIBS ?= -lm -pthread

CUDA_HOME ?= $(shell if [ -x /usr/local/cuda/bin/nvcc ]; then \
	printf '%s' /usr/local/cuda; \
	elif command -v nvcc >/dev/null 2>&1; then \
	dirname "$$(dirname "$$(command -v nvcc)")"; \
	else \
	printf '%s' /usr/local/cuda; \
	fi)
NVCC ?= $(CUDA_HOME)/bin/nvcc
# sm_75 = Tesla T4, the only GPU this project targets. There is
# deliberately no "native"/"auto" default.
CUDA_ARCH ?= sm_75
NVCCFLAGS ?= -O2 -g -lineinfo -arch=$(CUDA_ARCH) -Xcompiler -Wall -Xcompiler -pthread -std=c++14
CUDA_LDLIBS ?= -lm -Xcompiler -pthread -L$(CUDA_HOME)/lib64 -lcudart

SRC_DIRS := src/cli src/engine src/model src/cpu src/cuda src/stream src/cache src/serve
INCLUDES := -Iinclude $(addprefix -I,$(SRC_DIRS))
HEADERS  := $(wildcard include/*.h $(addsuffix /*.h,$(SRC_DIRS)) $(addsuffix /*.cuh,$(SRC_DIRS)))
BUILD    := build

vpath %.c  $(SRC_DIRS)
vpath %.cu $(SRC_DIRS)

# Host-only modules shared by the CPU and CUDA links (no CUDA headers, no
# HY4_WITH_CUDA define). hy4.c and hy4_engine.c are compiled twice: with
# and without HY4_WITH_CUDA.
LIB_C := hy4_prefix_cache hy4_serve hy4_snapshot_io hy4_snapshot_cache \
         hy4_daemon hy4_multiseq hy4_ssd hy4_gguf hy4_cpu hy4_cpu_session \
         hy4_tokenizer hy4_chat
LIB_C_OBJS := $(LIB_C:%=$(BUILD)/%.o)

CUDA_SRC := hy4_cuda hy4_cuda_forward hy4_cuda_stream hy4_cuda_session \
            hy4_cuda_dequant hy4_cuda_window hy4_cuda_profile hy4_cuda_resident
CUDA_OBJS := $(CUDA_SRC:%=$(BUILD)/%.o)

# Bit-exact device dequant: -fmad=false plus __fmul_rn/__fsub_rn keep the
# device arithmetic from contracting a*b-c into an FMA (the host reference
# multiplies then subtracts); -ffp-contract=off does the same for the host
# side. ONLY these two objects get the flags: applying them to every CUDA
# TU would change GEMV arithmetic and break every bit-exact baseline.
DEQUANT_EXTRA := -fmad=false -Xcompiler -ffp-contract=off -Xcompiler -Wno-unused-function
DEQUANT_OBJS  := $(BUILD)/hy4_cuda_dequant.o $(BUILD)/hy4_cuda_window.o
$(DEQUANT_OBJS): NVCC_EXTRA := $(DEQUANT_EXTRA)

.PHONY: all cuda cpu test clean print-config dequant-parity

# Default: CUDA on the T4. `make cpu` is a fast toolchain smoke test that
# skips nvcc (every CUDA CLI path is behind HY4_WITH_CUDA).
all: cuda
cuda: hy4
cpu: hy4-cpu-smoketest

hy4: $(BUILD)/hy4_cli_cuda.o $(BUILD)/hy4_engine_cuda.o $(LIB_C_OBJS) $(CUDA_OBJS)
	$(NVCC) $(NVCCFLAGS) $^ $(CUDA_LDLIBS) -o $@

hy4-cpu-smoketest: $(BUILD)/hy4_cli.o $(BUILD)/hy4_engine.o $(LIB_C_OBJS)
	$(CC) $(CFLAGS) $^ $(LDLIBS) -o $@

$(BUILD):
	mkdir -p $@

$(BUILD)/hy4_cli.o: src/cli/hy4.c $(HEADERS) | $(BUILD)
	$(CC) $(CFLAGS) $(INCLUDES) -c $< -o $@

$(BUILD)/hy4_cli_cuda.o: src/cli/hy4.c $(HEADERS) | $(BUILD)
	$(CC) $(CFLAGS) $(INCLUDES) -DHY4_WITH_CUDA -c $< -o $@

$(BUILD)/hy4_engine_cuda.o: src/engine/hy4_engine.c $(HEADERS) | $(BUILD)
	$(CC) $(CFLAGS) $(INCLUDES) -DHY4_WITH_CUDA -c $< -o $@

$(BUILD)/%.o: %.c $(HEADERS) | $(BUILD)
	$(CC) $(CFLAGS) $(INCLUDES) -c $< -o $@

$(BUILD)/%.o: %.cu $(HEADERS) | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $(NVCC_EXTRA) $(INCLUDES) -c $< -o $@

# Device-vs-host dequant parity checker (same arithmetic flags).
tests/test_cuda_dequant: tests/test_cuda_dequant.cu $(BUILD)/hy4_cuda_dequant.o $(HEADERS)
	$(NVCC) $(NVCCFLAGS) $(DEQUANT_EXTRA) $(INCLUDES) $< $(BUILD)/hy4_cuda_dequant.o $(CUDA_LDLIBS) -o $@

# Model-free checks; tests/dequant_parity.sh also runs real expert bytes.
dequant-parity: tests/test_cuda_dequant
	./tests/test_cuda_dequant --selftest-half
	./tests/test_cuda_dequant --negative
	./tests/test_cuda_dequant --random
	./tests/test_cuda_dequant --gemv-parity
	./tests/test_cuda_dequant --fast-parity

# Model-free host tests: no GPU, no GGUF, no network. This is what CI runs.
HOST_TESTS := tests/test_stream_layout tests/test_env

tests/test_stream_layout: tests/test_stream_layout.c $(HEADERS)
	$(CC) $(CFLAGS) $(INCLUDES) $< -lm -o $@

tests/test_env: tests/test_env.c $(HEADERS)
	$(CC) $(CFLAGS) $(INCLUDES) $< -o $@

# Real-weight host dequant dump (compare against gguf-py's dequantize()):
#   tests/test_dequant MODEL.gguf blk.1.ffn_down_exps.weight 4096
tests/test_dequant: tests/test_dequant.c $(BUILD)/hy4_gguf.o $(HEADERS)
	$(CC) $(CFLAGS) $(INCLUDES) $< $(BUILD)/hy4_gguf.o $(LDLIBS) -o $@

test: hy4-cpu-smoketest $(HOST_TESTS) tests/test_dequant
	./tests/test_stream_layout
	./tests/test_env
	./hy4-cpu-smoketest --prefix-index-selftest
	./hy4-cpu-smoketest --serve - 0
	./hy4-cpu-smoketest --snapshot-io selftest
	./hy4-cpu-smoketest --snapshot-cache selftest
	./hy4-cpu-smoketest --daemon-selftest
	./hy4-cpu-smoketest --sse-selftest
	./hy4-cpu-smoketest --multiseq-selftest
	@echo "make test: ALL PASS"

print-config:
	@echo "CC=$(CC)"
	@echo "NVCC=$(NVCC)"
	@echo "CUDA_HOME=$(CUDA_HOME)"
	@echo "CUDA_ARCH=$(CUDA_ARCH)"

clean:
	rm -rf $(BUILD) hy4 hy4-cpu-smoketest tests/test_cuda_dequant tests/test_dequant $(HOST_TESTS)
