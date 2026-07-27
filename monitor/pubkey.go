package main

import (
	"bytes"
	"encoding/hex"
	"fmt"
	"strings"

	"github.com/btcsuite/btcd/btcutil"
)

// extractPubkey finds the input spending addr and returns the hex public key from
// its P2PKH scriptSig (<sig> <pubkey>). The pubkey is the last push that decodes
// to 33 (compressed) or 65 (uncompressed) bytes. It is validated so that
// hash160(pubkey) == expectedHash160; a mismatch is an error (no false targets).
func extractPubkey(tx Tx, addr string, expectedHash160 []byte) (string, error) {
	for _, in := range tx.Inputs {
		if in.PrevoutAddress != addr {
			continue
		}
		var pkHex string
		for _, tok := range strings.Fields(in.ScriptSigASM) {
			b, err := hex.DecodeString(tok)
			if err != nil {
				continue
			}
			if len(b) == 33 || len(b) == 65 {
				pkHex = tok // last pubkey-shaped push wins (P2PKH: pubkey is last)
			}
		}
		if pkHex == "" {
			return "", fmt.Errorf("no pubkey-shaped push in scriptsig of tx %s", tx.Txid)
		}
		pk, _ := hex.DecodeString(pkHex)
		if !bytes.Equal(btcutil.Hash160(pk), expectedHash160) {
			return "", fmt.Errorf("pubkey hash160 mismatch for %s (tx %s)", addr, tx.Txid)
		}
		return pkHex, nil
	}
	return "", fmt.Errorf("no input spending %s in tx %s", addr, tx.Txid)
}
