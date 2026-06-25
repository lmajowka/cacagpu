package main

import (
	"os"
	"path/filepath"
	"testing"
)

func TestLoadPuzzlesDerivesP2PKHAddress(t *testing.T) {
	dir := t.TempDir()
	h160 := filepath.Join(dir, "hash160s.json")
	rng := filepath.Join(dir, "ranges.json")
	// Puzzle 1: hash160 of the compressed pubkey for privkey 1.
	os.WriteFile(h160, []byte(`{"hash160s":["751e76e8199196d454941c45d1b3a323f1433bd6","7dd65592d0ab2fe0d0257d571abf032cd9db93dc"]}`), 0644)
	os.WriteFile(rng, []byte(`{"ranges":[{"min":"0x1","max":"0x1","status":1},{"min":"0x2","max":"0x3","status":1}]}`), 0644)

	puzzles, err := loadPuzzles(h160, rng)
	if err != nil {
		t.Fatalf("loadPuzzles: %v", err)
	}
	if len(puzzles) != 2 {
		t.Fatalf("want 2 puzzles, got %d", len(puzzles))
	}
	if puzzles[0].Num != 1 {
		t.Errorf("puzzle[0].Num = %d, want 1", puzzles[0].Num)
	}
	const wantAddr = "1BgGZ9tcN4rm9KBzDn7KprQz87SZ26SAMH"
	if puzzles[0].Address != wantAddr {
		t.Errorf("puzzle[0].Address = %q, want %q", puzzles[0].Address, wantAddr)
	}
	if puzzles[0].Min != "0x1" || puzzles[0].Max != "0x1" {
		t.Errorf("puzzle[0] range = %s..%s, want 0x1..0x1", puzzles[0].Min, puzzles[0].Max)
	}
}

func TestLoadPuzzlesLengthMismatch(t *testing.T) {
	dir := t.TempDir()
	h160 := filepath.Join(dir, "hash160s.json")
	rng := filepath.Join(dir, "ranges.json")
	os.WriteFile(h160, []byte(`{"hash160s":["751e76e8199196d454941c45d1b3a323f1433bd6"]}`), 0644)
	os.WriteFile(rng, []byte(`{"ranges":[]}`), 0644)
	if _, err := loadPuzzles(h160, rng); err == nil {
		t.Fatal("expected error on length mismatch, got nil")
	}
}
