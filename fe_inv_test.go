package main

import (
	"bytes"
	"crypto/rand"
	"math/big"
	"testing"
)

// secp256k1 field prime p = 2^256 - 2^32 - 977.
var fieldP, _ = new(big.Int).SetString(
	"FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F", 16)

// TestGPUFieldInverseMatchesReference verifica que o fe_inv da GPU (addition
// chain) bate com big.Int.ModInverse mod p em elementos fixos + aleatórios.
func TestGPUFieldInverseMatchesReference(t *testing.T) {
	if n, err := gpuDeviceCount(); err != nil || n < 1 {
		t.Skipf("no CUDA device available: %v", err)
	}

	elems := []*big.Int{
		big.NewInt(1), big.NewInt(2), big.NewInt(3),
		new(big.Int).Sub(fieldP, big.NewInt(1)), // p-1
		new(big.Int).Sub(fieldP, big.NewInt(2)), // p-2
	}
	for i := 0; i < 256; i++ {
		b := make([]byte, 32)
		rand.Read(b)
		v := new(big.Int).SetBytes(b)
		v.Mod(v, fieldP)
		if v.Sign() == 0 {
			v.SetInt64(1)
		}
		elems = append(elems, v)
	}

	in := make([][]byte, len(elems))
	for i, v := range elems {
		b := make([]byte, 32)
		v.FillBytes(b) // big-endian, zero-padded a 32 bytes
		in[i] = b
	}

	got, err := gpuFeInvBatch(in)
	if err != nil {
		t.Fatalf("gpuFeInvBatch: %v", err)
	}

	for i, v := range elems {
		want := new(big.Int).ModInverse(v, fieldP)
		wb := make([]byte, 32)
		want.FillBytes(wb)
		if !bytes.Equal(got[i], wb) {
			t.Errorf("inv(%x):\n  gpu  %x\n  want %x", in[i], got[i], wb)
		}
	}
}
