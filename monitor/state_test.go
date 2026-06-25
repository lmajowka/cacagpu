package main

import (
	"path/filepath"
	"testing"
)

func TestStateRoundTrip(t *testing.T) {
	path := filepath.Join(t.TempDir(), "state.json")
	st, err := loadState(path) // missing file -> empty
	if err != nil {
		t.Fatalf("loadState: %v", err)
	}
	if st.Has(71) {
		t.Error("fresh state should not have 71")
	}
	if err := st.Mark(71); err != nil {
		t.Fatalf("Mark: %v", err)
	}

	st2, err := loadState(path) // reload from disk
	if err != nil {
		t.Fatalf("reload: %v", err)
	}
	if !st2.Has(71) {
		t.Error("reloaded state should have 71")
	}
	if st2.Has(72) {
		t.Error("reloaded state should not have 72")
	}
}
