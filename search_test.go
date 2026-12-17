package main

import (
	"bytes"
	"encoding/hex"
	"math/big"
	"os"
	"path/filepath"
	"testing"
)

// TestGeneratorHash160 anchors the CPU reference used to validate the GPU:
// the compressed public key of private key 1 is the secp256k1 generator,
// whose hash160 is a well-known constant.
func TestGeneratorHash160(t *testing.T) {
	got, err := privateKeyToHash160(padPrivateKey(big.NewInt(1).Bytes(), 32))
	if err != nil {
		t.Fatal(err)
	}
	const want = "751e76e8199196d454941c45d1b3a323f1433bd6"
	if hex.EncodeToString(got) != want {
		t.Fatalf("hash160 of generator: got %x want %s", got, want)
	}
}

func TestReportMatchVerifiesTarget(t *testing.T) {
	key := padPrivateKey(big.NewInt(1).Bytes(), 32)
	target, err := privateKeyToHash160(key)
	if err != nil {
		t.Fatal(err)
	}

	// Isolate the relative output path and capture stdout for both cases.
	cwd, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Chdir(t.TempDir()); err != nil {
		t.Fatal(err)
	}
	defer os.Chdir(cwd)
	out, err := os.Create("stdout")
	if err != nil {
		t.Fatal(err)
	}
	defer out.Close()
	stdout := os.Stdout
	os.Stdout = out
	defer func() { os.Stdout = stdout }()

	mismatch := bytes.Clone(target)
	mismatch[len(mismatch)-1] ^= 1
	reportMatch(key, mismatch)
	log, err := os.ReadFile("stdout")
	if err != nil {
		t.Fatal(err)
	}
	keyHex := []byte(hex.EncodeToString(key))
	if bytes.Contains(log, []byte("MATCH FOUND")) || bytes.Contains(log, keyHex) {
		t.Error("reported a match or printed the key for a mismatched target")
	}
	files, err := filepath.Glob("found_key_*.txt")
	if err != nil {
		t.Fatal(err)
	}
	if len(files) != 0 {
		t.Fatalf("saved a key for a mismatched target: %v", files)
	}

	reportMatch(key, target)
	saved, err := os.ReadFile("found_key_" + hex.EncodeToString(target[:4]) + ".txt")
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Contains(saved, keyHex) {
		t.Error("verified key missing from output file")
	}
}
