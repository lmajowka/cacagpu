package main

import (
	"encoding/hex"
	"strings"
	"testing"
)

// Compressed pubkey for privkey 1; its hash160 is puzzle 1's hash160.
const pk1 = "0279be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798"
const pk1Hash160 = "751e76e8199196d454941c45d1b3a323f1433bd6"

func TestExtractPubkeyValid(t *testing.T) {
	dummySig := strings.Repeat("ab", 71) // 71 bytes, not pubkey-shaped
	asm := "OP_PUSHBYTES_71 " + dummySig + " OP_PUSHBYTES_33 " + pk1
	tx := Tx{Txid: "bb22", Inputs: []TxInput{
		{PrevoutAddress: "OTHER", ScriptSigASM: "OP_PUSHBYTES_33 02beef"},
		{PrevoutAddress: "ADDR1", ScriptSigASM: asm},
	}}
	want, _ := hex.DecodeString(pk1Hash160)
	got, err := extractPubkey(tx, "ADDR1", want)
	if err != nil {
		t.Fatalf("extractPubkey: %v", err)
	}
	if got != pk1 {
		t.Errorf("pubkey = %q, want %q", got, pk1)
	}
}

func TestExtractPubkeyHash160Mismatch(t *testing.T) {
	asm := "OP_PUSHBYTES_33 " + pk1
	tx := Tx{Txid: "bb22", Inputs: []TxInput{{PrevoutAddress: "ADDR1", ScriptSigASM: asm}}}
	wrong, _ := hex.DecodeString("0000000000000000000000000000000000000000")
	if _, err := extractPubkey(tx, "ADDR1", wrong); err == nil {
		t.Fatal("expected hash160 mismatch error, got nil")
	}
}

func TestExtractPubkeyNoSpendingInput(t *testing.T) {
	tx := Tx{Txid: "bb22", Inputs: []TxInput{{PrevoutAddress: "OTHER", ScriptSigASM: "OP_PUSHBYTES_33 " + pk1}}}
	want, _ := hex.DecodeString(pk1Hash160)
	if _, err := extractPubkey(tx, "ADDR1", want); err == nil {
		t.Fatal("expected error when no input spends addr, got nil")
	}
}
