package main

import (
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestMempoolSourceAddressStatus(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/address/ADDR1" {
			w.Write([]byte(`{"chain_stats":{"funded_txo_sum":5000,"spent_txo_sum":1000,"spent_txo_count":2},"mempool_stats":{"funded_txo_sum":0,"spent_txo_sum":0,"spent_txo_count":0}}`))
			return
		}
		http.NotFound(w, r)
	}))
	defer srv.Close()

	src := NewMempoolSpaceSource(srv.URL)
	st, err := src.AddressStatus("ADDR1")
	if err != nil {
		t.Fatalf("AddressStatus: %v", err)
	}
	if st.BalanceSat != 4000 {
		t.Errorf("BalanceSat = %d, want 4000", st.BalanceSat)
	}
	if !st.HasSpent {
		t.Error("HasSpent = false, want true (spent_txo_count=2)")
	}
}

func TestMempoolSourceSpendingTx(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/address/ADDR1/txs" {
			w.Write([]byte(`[
				{"txid":"aa11","vin":[{"scriptsig_asm":"OP_PUSHBYTES_33 02ab","prevout":{"scriptpubkey_address":"OTHER"}}]},
				{"txid":"bb22","vin":[{"scriptsig_asm":"OP_PUSHBYTES_71 dead OP_PUSHBYTES_33 02beef","prevout":{"scriptpubkey_address":"ADDR1"}}]}
			]`))
			return
		}
		http.NotFound(w, r)
	}))
	defer srv.Close()

	src := NewMempoolSpaceSource(srv.URL)
	tx, err := src.SpendingTx("ADDR1")
	if err != nil {
		t.Fatalf("SpendingTx: %v", err)
	}
	if tx.Txid != "bb22" {
		t.Errorf("Txid = %q, want bb22", tx.Txid)
	}
	var found bool
	for _, in := range tx.Inputs {
		if in.PrevoutAddress == "ADDR1" && in.ScriptSigASM == "OP_PUSHBYTES_71 dead OP_PUSHBYTES_33 02beef" {
			found = true
		}
	}
	if !found {
		t.Errorf("did not find the ADDR1-spending input with its scriptsig; inputs=%+v", tx.Inputs)
	}
}

func TestMempoolSourceRetriesTransient(t *testing.T) {
	var hits int
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		hits++
		if hits == 1 {
			w.WriteHeader(http.StatusServiceUnavailable) // 503 -> should retry
			return
		}
		w.Write([]byte(`{"chain_stats":{"funded_txo_sum":10,"spent_txo_sum":0,"spent_txo_count":0},"mempool_stats":{"funded_txo_sum":0,"spent_txo_sum":0,"spent_txo_count":0}}`))
	}))
	defer srv.Close()

	src := NewMempoolSpaceSource(srv.URL)
	st, err := src.AddressStatus("ADDR1")
	if err != nil {
		t.Fatalf("AddressStatus after retry: %v", err)
	}
	if st.BalanceSat != 10 || hits < 2 {
		t.Errorf("expected recovery after 503 (hits=%d, balance=%d)", hits, st.BalanceSat)
	}
}
