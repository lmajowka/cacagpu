package main

/*
#cgo CFLAGS: -I${SRCDIR}/gpu
#cgo LDFLAGS: -L${SRCDIR}/gpu -lsecp256k1gpu -L/usr/lib/x86_64-linux-gnu -lcudart -lstdc++
#include <stdlib.h>
#include "secp256k1_gpu.h"
*/
import "C"

import (
	"fmt"
	"unsafe"
)

// gpuDeviceCount returns the number of CUDA devices, or an error.
func gpuDeviceCount() (int, error) {
	n := int(C.gpu_device_count())
	if n < 0 {
		return 0, fmt.Errorf("cudaGetDeviceCount failed (code %d)", -n)
	}
	return n, nil
}

// gpuDeviceName returns the name of CUDA device 0.
func gpuDeviceName() (string, error) {
	buf := make([]byte, 256)
	rc := int(C.gpu_device_name((*C.char)(unsafe.Pointer(&buf[0])), C.int(len(buf))))
	if rc != 0 {
		return "", fmt.Errorf("cudaGetDeviceProperties failed (code %d)", -rc)
	}
	n := 0
	for n < len(buf) && buf[n] != 0 {
		n++
	}
	return string(buf[:n]), nil
}

// gpuSearchLaneMultiple returns the granularity lane counts must be a multiple of.
func gpuSearchLaneMultiple() int {
	return int(C.gpu_search_lane_multiple())
}

// gpuHash160Batch computes hash160(compressed pubkey) for each 32-byte big-endian
// private key on the GPU. Used by the correctness test against the CPU reference.
func gpuHash160Batch(keys [][]byte) ([][]byte, error) {
	n := len(keys)
	if n == 0 {
		return nil, nil
	}
	flat := make([]byte, n*32)
	for i, k := range keys {
		copy(flat[i*32+32-len(k):(i+1)*32], k) // right-align (big-endian, zero-padded)
	}
	out := make([]byte, n*20)
	rc := int(C.gpu_hash160_batch(
		(*C.uchar)(unsafe.Pointer(&flat[0])),
		C.int(n),
		(*C.uchar)(unsafe.Pointer(&out[0]))))
	if rc != 0 {
		return nil, fmt.Errorf("gpu_hash160_batch failed (code %d)", -rc)
	}
	result := make([][]byte, n)
	for i := range result {
		result[i] = out[i*20 : (i+1)*20]
	}
	return result, nil
}

// gpuFeInvBatch computes the modular inverse (mod p) of each 32-byte big-endian
// field element on the GPU. Used by the addition-chain inverse correctness test.
func gpuFeInvBatch(elems [][]byte) ([][]byte, error) {
	n := len(elems)
	if n == 0 {
		return nil, nil
	}
	flat := make([]byte, n*32)
	for i, e := range elems {
		copy(flat[i*32+32-len(e):(i+1)*32], e)
	}
	out := make([]byte, n*32)
	rc := int(C.gpu_fe_inv_batch(
		(*C.uchar)(unsafe.Pointer(&flat[0])),
		C.int(n),
		(*C.uchar)(unsafe.Pointer(&out[0]))))
	if rc != 0 {
		return nil, fmt.Errorf("gpu_fe_inv_batch failed (code %d)", -rc)
	}
	result := make([][]byte, n)
	for i := range result {
		result[i] = out[i*32 : (i+1)*32]
	}
	return result, nil
}

// gpuSearch is a handle to a running GPU search with persistent device state.
type gpuSearch struct {
	ctx    *C.GpuSearchCtx
	nLanes int
}

// gpuSearchInit uploads the target and per-lane seed keys and seeds the device
// points. seedsBE must be nLanes*32 bytes (big-endian keys), nLanes a multiple
// of gpuSearchLaneMultiple().
func gpuSearchInit(target []byte, seedsBE []byte, nLanes int) (*gpuSearch, error) {
	if len(target) != 20 {
		return nil, fmt.Errorf("target must be 20 bytes, got %d", len(target))
	}
	if len(seedsBE) != nLanes*32 {
		return nil, fmt.Errorf("seeds must be %d bytes, got %d", nLanes*32, len(seedsBE))
	}
	ctx := C.gpu_search_init(
		(*C.uchar)(unsafe.Pointer(&target[0])),
		(*C.uchar)(unsafe.Pointer(&seedsBE[0])),
		C.int(nLanes))
	if ctx == nil {
		return nil, fmt.Errorf("gpu_search_init failed")
	}
	return &gpuSearch{ctx: ctx, nLanes: nLanes}, nil
}

// run advances every lane by `steps` keys. If a match is found it returns the
// 32-byte big-endian private key.
func (s *gpuSearch) run(steps uint64) (found bool, key []byte, err error) {
	out := make([]byte, 32)
	rc := int(C.gpu_search_run(s.ctx, C.ulonglong(steps), (*C.uchar)(unsafe.Pointer(&out[0]))))
	if rc < 0 {
		return false, nil, fmt.Errorf("gpu_search_run failed (code %d)", -rc)
	}
	if rc == 1 {
		return true, out, nil
	}
	return false, nil, nil
}

func (s *gpuSearch) free() {
	if s.ctx != nil {
		C.gpu_search_free(s.ctx)
		s.ctx = nil
	}
}
