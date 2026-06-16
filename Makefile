# GPU Bitcoin puzzle finder.
#
# Requires: NVIDIA CUDA toolkit (nvcc) and a native Linux Go toolchain.
# The GPU kernel is compiled with nvcc into a static library, then linked into
# the Go binary via cgo. Produces a Linux ELF binary that runs under WSL using
# the WSL CUDA driver.

CUDA_ARCH ?= sm_86          # RTX 3050 = compute capability 8.6
CUDA_LIBDIR ?= /usr/lib/x86_64-linux-gnu
GPU_DIR := gpu
GPU_LIB := $(GPU_DIR)/libsecp256k1gpu.a
BIN := bitcoin_finder

.PHONY: all clean test

all: $(BIN)

$(GPU_DIR)/secp256k1_gpu.o: $(GPU_DIR)/secp256k1_gpu.cu $(GPU_DIR)/secp256k1_gpu.h
	nvcc -O3 -arch=$(CUDA_ARCH) -c $< -o $@

$(GPU_LIB): $(GPU_DIR)/secp256k1_gpu.o
	ar rcs $@ $<

$(BIN): $(GPU_LIB) $(wildcard *.go)
	CGO_ENABLED=1 go build -o $(BIN) .

test: $(GPU_LIB)
	CGO_ENABLED=1 go test ./...

clean:
	rm -f $(GPU_DIR)/*.o $(GPU_LIB) $(BIN)
