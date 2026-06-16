package main

import (
	"bytes"
	"crypto/rand"
	"encoding/hex"
	"math/big"
	"testing"
)

// TestGPUHash160MatchesReference verifies the GPU pipeline (scalar mult +
// SHA256 + RIPEMD160) produces byte-identical hash160s to the btcec CPU
// reference across a spread of fixed and random keys. This is the correctness
// gate for the GPU field/curve/hash math.
func TestGPUHash160MatchesReference(t *testing.T) {
	if n, err := gpuDeviceCount(); err != nil || n < 1 {
		t.Skipf("no CUDA device available: %v", err)
	}

	keys := [][]byte{
		big.NewInt(1).Bytes(),
		big.NewInt(2).Bytes(),
		big.NewInt(0x1000).Bytes(),
		big.NewInt(0xdeadbeef).Bytes(),
	}
	hexKey := func(s string) []byte {
		b, _ := hex.DecodeString(s)
		return b
	}
	keys = append(keys,
		hexKey("0000000000000000000000000000000000000000000000000000000123456789"),
		hexKey("00000000000000000000000000000000000000000000000fffffffffffffffff"),
		hexKey("000000000000000000000000000000000000000000000000abcdef0123456789"),
		hexKey("8000000000000000000000000000000000000000000000000000000000000000"),
		hexKey("fffffffffffffffffffffffffffffffebaaedce6af48a03bbfd25e8cd0364140"), // n-1
	)
	// Add random keys.
	for i := 0; i < 64; i++ {
		b := make([]byte, 32)
		rand.Read(b)
		b[0] &= 0x7f // keep well below curve order
		keys = append(keys, b)
	}

	got, err := gpuHash160Batch(keys)
	if err != nil {
		t.Fatalf("gpuHash160Batch: %v", err)
	}
	for i, k := range keys {
		want, err := privateKeyToHash160(padPrivateKey(k, 32))
		if err != nil {
			t.Fatalf("reference failed for key %x: %v", k, err)
		}
		if !bytes.Equal(got[i], want) {
			t.Errorf("key %x:\n  gpu  %x\n  want %x", k, got[i], want)
		}
	}
}

// TestGPUSearchFindsKey runs the full search machinery against a tiny range
// containing a known key, confirming the step kernel + seed/found accounting
// recover the right private key.
func TestGPUSearchFindsKey(t *testing.T) {
	if n, err := gpuDeviceCount(); err != nil || n < 1 {
		t.Skipf("no CUDA device available: %v", err)
	}

	// Target key 0x1234ABCD; place lane seeds straddling it so a short walk hits it.
	targetKey := big.NewInt(0x1234ABCD)
	target, err := privateKeyToHash160(padPrivateKey(targetKey.Bytes(), 32))
	if err != nil {
		t.Fatal(err)
	}

	mult := gpuSearchLaneMultiple()
	nLanes := mult // one block worth
	seeds := make([]byte, nLanes*32)
	// Lane 0 starts a few keys below the target so a short forward walk reaches it.
	start := new(big.Int).Sub(targetKey, big.NewInt(5))
	copy(seeds[32-len(start.Bytes()):32], start.Bytes())
	// Remaining lanes start elsewhere (won't match).
	for i := 1; i < nLanes; i++ {
		v := big.NewInt(int64(1000000 + i))
		copy(seeds[i*32+32-len(v.Bytes()):(i+1)*32], v.Bytes())
	}

	s, err := gpuSearchInit(target, seeds, nLanes)
	if err != nil {
		t.Fatal(err)
	}
	defer s.free()

	found, key, err := s.run(20)
	if err != nil {
		t.Fatal(err)
	}
	if !found {
		t.Fatal("expected to find the key, got no match")
	}
	gotKey := new(big.Int).SetBytes(key)
	if gotKey.Cmp(targetKey) != 0 {
		t.Fatalf("found wrong key: got %x want %x", gotKey, targetKey)
	}
}
