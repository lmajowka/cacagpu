package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestWriteTarget(t *testing.T) {
	dir := t.TempDir()
	tg := Target{Puzzle: 71, Address: "1abc", Pubkey: "02beef", BalanceSat: 7100000000, SourceTxid: "bb22", DetectedAt: "2026-06-25T00:00:00Z"}
	tg.Range.Min = "0x400000000000000000"
	tg.Range.Max = "0x7fffffffffffffffff"

	path, err := writeTarget(dir, tg)
	if err != nil {
		t.Fatalf("writeTarget: %v", err)
	}
	if filepath.Base(path) != "target_71.json" {
		t.Errorf("path base = %q, want target_71.json", filepath.Base(path))
	}
	b, _ := os.ReadFile(path)
	var got Target
	if err := json.Unmarshal(b, &got); err != nil {
		t.Fatalf("unmarshal written target: %v", err)
	}
	if got.Puzzle != 71 || got.Pubkey != "02beef" || got.Range.Min != "0x400000000000000000" {
		t.Errorf("round-trip mismatch: %+v", got)
	}
}

func TestRunHookPlaceholder(t *testing.T) {
	dir := t.TempDir()
	target := filepath.Join(dir, "target_71.json")
	os.WriteFile(target, []byte(`{"puzzle":71}`), 0644)
	copyDest := filepath.Join(dir, "copied.json")

	if err := runHook("cp {target} "+copyDest, target); err != nil {
		t.Fatalf("runHook: %v", err)
	}
	b, err := os.ReadFile(copyDest)
	if err != nil || !strings.Contains(string(b), "71") {
		t.Fatalf("hook did not copy target via {target}; err=%v content=%q", err, string(b))
	}
}

func TestRunHookAppendsPath(t *testing.T) {
	dir := t.TempDir()
	target := filepath.Join(dir, "target_71.json")
	record := filepath.Join(dir, "record.txt")
	script := filepath.Join(dir, "hook.sh")
	os.WriteFile(script, []byte("#!/bin/sh\necho \"$1\" > "+record+"\n"), 0755)

	if err := runHook(script, target); err != nil {
		t.Fatalf("runHook: %v", err)
	}
	b, err := os.ReadFile(record)
	if err != nil || strings.TrimSpace(string(b)) != target {
		t.Fatalf("hook did not receive target as last arg; err=%v content=%q want=%q", err, strings.TrimSpace(string(b)), target)
	}
}

func TestRunHookEmptyIsNoop(t *testing.T) {
	if err := runHook("", "/whatever"); err != nil {
		t.Fatalf("empty hook should be no-op, got %v", err)
	}
}
