package main

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"time"
)

// Status is the on-chain summary of a puzzle address.
type Status struct {
	BalanceSat int64
	HasSpent   bool
}

// TxInput is one input of a spending transaction (only fields we need).
type TxInput struct {
	PrevoutAddress string
	ScriptSigASM   string
}

// Tx is a spending transaction reduced to its inputs.
type Tx struct {
	Txid   string
	Inputs []TxInput
}

// ChainSource abstracts the blockchain data backend (default: mempool.space).
type ChainSource interface {
	AddressStatus(addr string) (Status, error)
	SpendingTx(addr string) (Tx, error)
}

// MempoolSpaceSource implements ChainSource over the mempool.space REST API.
type MempoolSpaceSource struct {
	BaseURL string
	Client  *http.Client
}

func NewMempoolSpaceSource(baseURL string) *MempoolSpaceSource {
	return &MempoolSpaceSource{
		BaseURL: baseURL,
		Client:  &http.Client{Timeout: 20 * time.Second},
	}
}

// getJSON GETs BaseURL+path and decodes JSON into v, retrying transient failures
// (network errors, HTTP 429/5xx) up to 3 attempts with exponential backoff.
func (s *MempoolSpaceSource) getJSON(path string, v interface{}) error {
	var lastErr error
	backoff := 500 * time.Millisecond
	for attempt := 0; attempt < 3; attempt++ {
		if attempt > 0 {
			time.Sleep(backoff)
			backoff *= 2
		}
		resp, err := s.Client.Get(s.BaseURL + path)
		if err != nil {
			lastErr = err
			continue
		}
		body, rerr := io.ReadAll(resp.Body)
		resp.Body.Close()
		if rerr != nil {
			lastErr = rerr
			continue
		}
		if resp.StatusCode == http.StatusTooManyRequests || resp.StatusCode >= 500 {
			lastErr = fmt.Errorf("GET %s: status %d", path, resp.StatusCode)
			continue
		}
		if resp.StatusCode != http.StatusOK {
			return fmt.Errorf("GET %s: status %d: %s", path, resp.StatusCode, string(body))
		}
		return json.Unmarshal(body, v)
	}
	return lastErr
}

type addrStats struct {
	FundedTxoSum  int64 `json:"funded_txo_sum"`
	SpentTxoSum   int64 `json:"spent_txo_sum"`
	SpentTxoCount int64 `json:"spent_txo_count"`
}

type addrResp struct {
	ChainStats   addrStats `json:"chain_stats"`
	MempoolStats addrStats `json:"mempool_stats"`
}

func (s *MempoolSpaceSource) AddressStatus(addr string) (Status, error) {
	var r addrResp
	if err := s.getJSON("/address/"+addr, &r); err != nil {
		return Status{}, err
	}
	bal := (r.ChainStats.FundedTxoSum - r.ChainStats.SpentTxoSum) +
		(r.MempoolStats.FundedTxoSum - r.MempoolStats.SpentTxoSum)
	spent := r.ChainStats.SpentTxoCount > 0 || r.MempoolStats.SpentTxoCount > 0
	return Status{BalanceSat: bal, HasSpent: spent}, nil
}

type mpPrevout struct {
	ScriptpubkeyAddress string `json:"scriptpubkey_address"`
}

type mpVin struct {
	ScriptsigAsm string    `json:"scriptsig_asm"`
	Prevout      mpPrevout `json:"prevout"`
}

type mpTx struct {
	Txid string  `json:"txid"`
	Vin  []mpVin `json:"vin"`
}

// SpendingTx returns the first transaction that has an input spending addr (the
// tx that revealed the pubkey).
func (s *MempoolSpaceSource) SpendingTx(addr string) (Tx, error) {
	var txs []mpTx
	if err := s.getJSON("/address/"+addr+"/txs", &txs); err != nil {
		return Tx{}, err
	}
	for _, t := range txs {
		spends := false
		for _, vin := range t.Vin {
			if vin.Prevout.ScriptpubkeyAddress == addr {
				spends = true
				break
			}
		}
		if !spends {
			continue
		}
		inputs := make([]TxInput, 0, len(t.Vin))
		for _, vin := range t.Vin {
			inputs = append(inputs, TxInput{
				PrevoutAddress: vin.Prevout.ScriptpubkeyAddress,
				ScriptSigASM:   vin.ScriptsigAsm,
			})
		}
		return Tx{Txid: t.Txid, Inputs: inputs}, nil
	}
	return Tx{}, fmt.Errorf("no tx spending %s found", addr)
}
