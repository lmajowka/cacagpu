package main

import (
	"encoding/hex"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// mockSource is an in-memory ChainSource for tests.
type mockSource struct {
	status map[string]Status
	tx     map[string]Tx
	errs   map[string]error // addr -> error for AddressStatus
}

func (m *mockSource) AddressStatus(addr string) (Status, error) {
	if e := m.errs[addr]; e != nil {
		return Status{}, e
	}
	return m.status[addr], nil
}
func (m *mockSource) SpendingTx(addr string) (Tx, error) {
	return m.tx[addr], nil
}

func TestScanOnceClass1(t *testing.T) {
	dir := t.TempDir()
	outDir := filepath.Join(dir, "targets")
	record := filepath.Join(dir, "fired.log")

	h1, _ := hex.DecodeString(pk1Hash160) // puzzle 1's hash160 (matches pk1)
	puzzles := []Puzzle{
		{Num: 1, Hash160: h1, Address: "ADDR1", Min: "0x1", Max: "0x1"},                 // class-1 target
		{Num: 2, Hash160: []byte("xxxxxxxxxxxxxxxxxxxx"), Address: "ADDR2", Min: "0x2", Max: "0x3"}, // funded, never spent
		{Num: 3, Hash160: []byte("yyyyyyyyyyyyyyyyyyyy"), Address: "ADDR3", Min: "0x4", Max: "0x7"}, // spent but empty
	}
	src := &mockSource{
		status: map[string]Status{
			"ADDR1": {BalanceSat: 100, HasSpent: true},
			"ADDR2": {BalanceSat: 100, HasSpent: false},
			"ADDR3": {BalanceSat: 0, HasSpent: true},
		},
		tx: map[string]Tx{
			"ADDR1": {Txid: "bb22", Inputs: []TxInput{{PrevoutAddress: "ADDR1", ScriptSigASM: "OP_PUSHBYTES_33 " + pk1}}},
		},
	}
	st, _ := loadState(filepath.Join(dir, "state.json"))
	sc := &Scanner{Puzzles: puzzles, Source: src, State: st, OutputDir: outDir, HookCmd: "echo {target} >> " + record}

	sc.scanOnce()

	// Only puzzle 1 should produce a target.
	if _, err := os.Stat(filepath.Join(outDir, "target_1.json")); err != nil {
		t.Errorf("expected target_1.json: %v", err)
	}
	if _, err := os.Stat(filepath.Join(outDir, "target_2.json")); err == nil {
		t.Error("puzzle 2 (never spent) must not produce a target")
	}
	if _, err := os.Stat(filepath.Join(outDir, "target_3.json")); err == nil {
		t.Error("puzzle 3 (empty balance) must not produce a target")
	}
	if !st.Has(1) {
		t.Error("puzzle 1 should be marked fired")
	}
	rec, _ := os.ReadFile(record)
	if !strings.Contains(string(rec), "target_1.json") {
		t.Errorf("hook should have fired for target_1.json; record=%q", string(rec))
	}

	// Second pass: dedup — no second hook line for puzzle 1.
	sc.scanOnce()
	rec2, _ := os.ReadFile(record)
	if strings.Count(string(rec2), "target_1.json") != 1 {
		t.Errorf("expected exactly one hook fire for puzzle 1 (dedup); record=%q", string(rec2))
	}
}

func TestScanOnceSurvivesSourceError(t *testing.T) {
	dir := t.TempDir()
	h1, _ := hex.DecodeString(pk1Hash160)
	puzzles := []Puzzle{
		{Num: 1, Hash160: h1, Address: "ADDR_ERR", Min: "0x1", Max: "0x1"},
		{Num: 2, Hash160: h1, Address: "ADDR1", Min: "0x1", Max: "0x1"},
	}
	src := &mockSource{
		status: map[string]Status{"ADDR1": {BalanceSat: 100, HasSpent: true}},
		errs:   map[string]error{"ADDR_ERR": os.ErrDeadlineExceeded},
		tx:     map[string]Tx{"ADDR1": {Txid: "bb22", Inputs: []TxInput{{PrevoutAddress: "ADDR1", ScriptSigASM: "OP_PUSHBYTES_33 " + pk1}}}},
	}
	st, _ := loadState(filepath.Join(dir, "state.json"))
	sc := &Scanner{Puzzles: puzzles, Source: src, State: st, OutputDir: filepath.Join(dir, "targets")}

	sc.scanOnce() // must not panic/abort despite ADDR_ERR

	if !st.Has(2) {
		t.Error("puzzle 2 should still be processed after puzzle 1's address errored")
	}
}
