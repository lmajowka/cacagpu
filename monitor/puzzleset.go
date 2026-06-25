package main

import (
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"

	"github.com/btcsuite/btcd/btcutil"
	"github.com/btcsuite/btcd/chaincfg"
)

// Puzzle is one Bitcoin puzzle entry: its index, target hash160, derived P2PKH
// address, and key range bounds (0x-prefixed hex).
type Puzzle struct {
	Num     int
	Hash160 []byte
	Address string
	Min     string
	Max     string
}

type hash160File struct {
	Hash160s []string `json:"hash160s"`
}

type rangeEntry struct {
	Min string `json:"min"`
	Max string `json:"max"`
}

type rangeFile struct {
	Ranges []rangeEntry `json:"ranges"`
}

// loadPuzzles reads hash160s.json and ranges.json, aligns them by index, and
// derives the mainnet P2PKH address for each hash160. Puzzle number = index + 1.
func loadPuzzles(hash160Path, rangesPath string) ([]Puzzle, error) {
	hb, err := os.ReadFile(hash160Path)
	if err != nil {
		return nil, fmt.Errorf("read %s: %w", hash160Path, err)
	}
	var hf hash160File
	if err := json.Unmarshal(hb, &hf); err != nil {
		return nil, fmt.Errorf("parse %s: %w", hash160Path, err)
	}
	rb, err := os.ReadFile(rangesPath)
	if err != nil {
		return nil, fmt.Errorf("read %s: %w", rangesPath, err)
	}
	var rf rangeFile
	if err := json.Unmarshal(rb, &rf); err != nil {
		return nil, fmt.Errorf("parse %s: %w", rangesPath, err)
	}
	if len(hf.Hash160s) != len(rf.Ranges) {
		return nil, fmt.Errorf("hash160s (%d) and ranges (%d) length mismatch",
			len(hf.Hash160s), len(rf.Ranges))
	}
	puzzles := make([]Puzzle, 0, len(hf.Hash160s))
	for i, hs := range hf.Hash160s {
		h, err := hex.DecodeString(hs)
		if err != nil {
			return nil, fmt.Errorf("hash160[%d] %q: %w", i, hs, err)
		}
		addr, err := btcutil.NewAddressPubKeyHash(h, &chaincfg.MainNetParams)
		if err != nil {
			return nil, fmt.Errorf("derive address[%d]: %w", i, err)
		}
		puzzles = append(puzzles, Puzzle{
			Num:     i + 1,
			Hash160: h,
			Address: addr.EncodeAddress(),
			Min:     rf.Ranges[i].Min,
			Max:     rf.Ranges[i].Max,
		})
	}
	return puzzles, nil
}
