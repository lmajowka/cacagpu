# Puzzle Pubkey Monitor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Construir um daemon Go que detecta puzzles abertos cuja chave pública já está exposta (Classe 1), grava um artefato de alvo e dispara um comando-hook configurável.

**Architecture:** Binário Go puro (sem cgo) no diretório `monitor/`. Um scanner periódico lê os endereços dos puzzles de `data/`, consulta a blockchain via uma interface `ChainSource` (implementação default sobre a REST do mempool.space), e para cada endereço com saldo > 0 que já gastou (pubkey exposta), extrai+valida a pubkey, grava `target_<puzzle>.json` e executa o hook. Estado persistido evita re-disparo.

**Tech Stack:** Go 1.21, stdlib (`net/http`, `encoding/json`, `os/exec`, `flag`), `github.com/btcsuite/btcd/btcutil` (Hash160 + derivação de endereço), `github.com/btcsuite/btcd/chaincfg`.

## Global Constraints

- **Sem cgo/CUDA.** Tudo vive em `monitor/` como `package main` próprio, separado do `package main` raiz (que tem o cgo da GPU). Build: `go build ./monitor`; testes: `go test ./monitor`. Nunca exige `CGO_ENABLED`/nvcc. Go está em `/usr/local/go/bin` (fora do PATH): prefixe comandos com `export PATH=$PATH:/usr/local/go/bin`.
- **Definição de alvo (Classe 1):** um puzzle é alvo sse `saldo atual > 0` **E** `tem ≥1 gasto no histórico` (pubkey exposta). Saldo 0 ou nunca-gastou → ignora.
- **Validação obrigatória da pubkey:** `hash160(pubkey)` extraída deve bater com o `hash160` do puzzle; se não bater, é erro e **não** dispara.
- **Resiliência:** erros de API/parse por endereço são logados e pulados — **nunca derrubam o daemon**. O `MempoolSpaceSource` faz retry com backoff em erros transitórios (timeout, HTTP 429/5xx).
- **Arquivos de dados:** `data/hash160s.json` = `{"hash160s":["<hex>",...]}`; `data/ranges.json` = `{"ranges":[{"min":"0x..","max":"0x..","status":N},...]}`. Alinhados por índice (161 entradas); puzzle número = índice + 1.
- **Contrato do `target.json`:** `{ "puzzle":N, "address":"...", "pubkey":"<hex>", "range":{"min":"0x..","max":"0x.."}, "balance_sat":N, "source_txid":"...", "detected_at":"RFC3339" }`.
- **Endereços são P2PKH mainnet** (version 0x00). Trabalho no branch `monitor-pubkey`.

---

### Task 1: puzzleset — carregar puzzles e derivar endereços

**Files:**
- Create: `monitor/puzzleset.go`
- Test: `monitor/puzzleset_test.go`

**Interfaces:**
- Produces:
  - `type Puzzle struct { Num int; Hash160 []byte; Address string; Min string; Max string }`
  - `func loadPuzzles(hash160Path, rangesPath string) ([]Puzzle, error)`

- [ ] **Step 1: Escrever o teste que falha**

Create `monitor/puzzleset_test.go`:

```go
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
```

- [ ] **Step 2: Rodar o teste e confirmar que falha**

Run: `export PATH=$PATH:/usr/local/go/bin && go test ./monitor -run TestLoadPuzzles`
Expected: FAIL na compilação (`undefined: loadPuzzles`).

- [ ] **Step 3: Implementar**

Create `monitor/puzzleset.go`:

```go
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
```

- [ ] **Step 4: Resolver dependências e rodar o teste (deve passar)**

Run:
```bash
export PATH=$PATH:/usr/local/go/bin
go mod tidy
go test ./monitor -run TestLoadPuzzles -v
```
Expected: PASS em `TestLoadPuzzlesDerivesP2PKHAddress` e `TestLoadPuzzlesLengthMismatch`. (`go mod tidy` adiciona `chaincfg` ao go.mod se necessário.)

- [ ] **Step 5: Commit**

```bash
git add monitor/puzzleset.go monitor/puzzleset_test.go go.mod go.sum
git commit -m "feat(monitor): load puzzles and derive P2PKH addresses"
```

---

### Task 2: ChainSource — interface + cliente mempool.space

**Files:**
- Create: `monitor/chainsource.go`
- Test: `monitor/chainsource_test.go`

**Interfaces:**
- Produces:
  - `type Status struct { BalanceSat int64; HasSpent bool }`
  - `type TxInput struct { PrevoutAddress string; ScriptSigASM string }`
  - `type Tx struct { Txid string; Inputs []TxInput }`
  - `type ChainSource interface { AddressStatus(addr string) (Status, error); SpendingTx(addr string) (Tx, error) }`
  - `func NewMempoolSpaceSource(baseURL string) *MempoolSpaceSource` (implementa `ChainSource`)

- [ ] **Step 1: Escrever o teste que falha**

Create `monitor/chainsource_test.go`:

```go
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
```

- [ ] **Step 2: Rodar o teste e confirmar que falha**

Run: `export PATH=$PATH:/usr/local/go/bin && go test ./monitor -run TestMempoolSource`
Expected: FAIL na compilação (`undefined: NewMempoolSpaceSource`).

- [ ] **Step 3: Implementar**

Create `monitor/chainsource.go`:

```go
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
		body, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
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
```

- [ ] **Step 4: Rodar os testes (devem passar)**

Run: `export PATH=$PATH:/usr/local/go/bin && go test ./monitor -run TestMempoolSource -v`
Expected: PASS nos três testes. (`TestMempoolSourceRetriesTransient` dorme ~500ms num retry — normal.)

- [ ] **Step 5: Commit**

```bash
git add monitor/chainsource.go monitor/chainsource_test.go
git commit -m "feat(monitor): ChainSource interface + mempool.space client with backoff"
```

---

### Task 3: pubkeyExtractor — extrair e validar a pubkey

**Files:**
- Create: `monitor/pubkey.go`
- Test: `monitor/pubkey_test.go`

**Interfaces:**
- Consumes: `Tx`, `TxInput` (Task 2).
- Produces: `func extractPubkey(tx Tx, addr string, expectedHash160 []byte) (string, error)`

- [ ] **Step 1: Escrever o teste que falha**

Create `monitor/pubkey_test.go`:

```go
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
```

- [ ] **Step 2: Rodar o teste e confirmar que falha**

Run: `export PATH=$PATH:/usr/local/go/bin && go test ./monitor -run TestExtractPubkey`
Expected: FAIL na compilação (`undefined: extractPubkey`).

- [ ] **Step 3: Implementar**

Create `monitor/pubkey.go`:

```go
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
```

- [ ] **Step 4: Rodar os testes (devem passar)**

Run: `export PATH=$PATH:/usr/local/go/bin && go test ./monitor -run TestExtractPubkey -v`
Expected: PASS nos três testes.

- [ ] **Step 5: Commit**

```bash
git add monitor/pubkey.go monitor/pubkey_test.go
git commit -m "feat(monitor): extract and validate pubkey from spending scriptSig"
```

---

### Task 4: state — conjunto persistido de alvos já disparados

**Files:**
- Create: `monitor/state.go`
- Test: `monitor/state_test.go`

**Interfaces:**
- Produces:
  - `func loadState(path string) (*State, error)`
  - `func (s *State) Has(num int) bool`
  - `func (s *State) Mark(num int) error`

- [ ] **Step 1: Escrever o teste que falha**

Create `monitor/state_test.go`:

```go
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
```

- [ ] **Step 2: Rodar o teste e confirmar que falha**

Run: `export PATH=$PATH:/usr/local/go/bin && go test ./monitor -run TestState`
Expected: FAIL na compilação (`undefined: loadState`).

- [ ] **Step 3: Implementar**

Create `monitor/state.go`:

```go
package main

import (
	"encoding/json"
	"os"
)

// State tracks which puzzles have already triggered, persisted to a JSON array of
// puzzle numbers so it survives restarts and never re-fires the hook.
type State struct {
	fired map[int]bool
	path  string
}

func loadState(path string) (*State, error) {
	s := &State{fired: map[int]bool{}, path: path}
	b, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return s, nil // empty state
		}
		return nil, err
	}
	var nums []int
	if err := json.Unmarshal(b, &nums); err != nil {
		return s, nil // corrupted -> start empty (idempotent re-scan)
	}
	for _, n := range nums {
		s.fired[n] = true
	}
	return s, nil
}

func (s *State) Has(num int) bool { return s.fired[num] }

func (s *State) Mark(num int) error {
	s.fired[num] = true
	nums := make([]int, 0, len(s.fired))
	for n := range s.fired {
		nums = append(nums, n)
	}
	b, err := json.Marshal(nums)
	if err != nil {
		return err
	}
	return os.WriteFile(s.path, b, 0600)
}
```

- [ ] **Step 4: Rodar o teste (deve passar)**

Run: `export PATH=$PATH:/usr/local/go/bin && go test ./monitor -run TestState -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add monitor/state.go monitor/state_test.go
git commit -m "feat(monitor): persisted fired-state to dedup triggers"
```

---

### Task 5: trigger — gravar target.json e executar o hook

**Files:**
- Create: `monitor/trigger.go`
- Test: `monitor/trigger_test.go`

**Interfaces:**
- Produces:
  - `type Target struct {...}` (campos conforme contrato em Global Constraints)
  - `func writeTarget(outputDir string, t Target) (string, error)`
  - `func runHook(hookCmd, targetPath string) error`
  - `func nowRFC3339() string`

- [ ] **Step 1: Escrever o teste que falha**

Create `monitor/trigger_test.go`:

```go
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
```

- [ ] **Step 2: Rodar o teste e confirmar que falha**

Run: `export PATH=$PATH:/usr/local/go/bin && go test ./monitor -run TestWriteTarget`
Expected: FAIL na compilação (`undefined: writeTarget`).

- [ ] **Step 3: Implementar**

Create `monitor/trigger.go`:

```go
package main

import (
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"
)

// Target is the artifact written on detection and consumed by the kangaroo solver.
type Target struct {
	Puzzle  int    `json:"puzzle"`
	Address string `json:"address"`
	Pubkey  string `json:"pubkey"`
	Range   struct {
		Min string `json:"min"`
		Max string `json:"max"`
	} `json:"range"`
	BalanceSat int64  `json:"balance_sat"`
	SourceTxid string `json:"source_txid"`
	DetectedAt string `json:"detected_at"`
}

// writeTarget writes target_<puzzle>.json into outputDir and returns its path.
func writeTarget(outputDir string, t Target) (string, error) {
	if err := os.MkdirAll(outputDir, 0755); err != nil {
		return "", err
	}
	path := filepath.Join(outputDir, fmt.Sprintf("target_%d.json", t.Puzzle))
	b, err := json.MarshalIndent(t, "", "  ")
	if err != nil {
		return "", err
	}
	if err := os.WriteFile(path, b, 0600); err != nil {
		return "", err
	}
	return path, nil
}

// runHook runs hookCmd via "sh -c", passing targetPath. If hookCmd contains the
// "{target}" placeholder it is substituted; otherwise targetPath is appended as
// the final argument. An empty hookCmd is a no-op.
func runHook(hookCmd, targetPath string) error {
	if strings.TrimSpace(hookCmd) == "" {
		return nil
	}
	var cmdline string
	if strings.Contains(hookCmd, "{target}") {
		cmdline = strings.ReplaceAll(hookCmd, "{target}", targetPath)
	} else {
		cmdline = hookCmd + " " + targetPath
	}
	cmd := exec.Command("sh", "-c", cmdline)
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	return cmd.Run()
}

func nowRFC3339() string { return time.Now().UTC().Format(time.RFC3339) }
```

- [ ] **Step 4: Rodar os testes (devem passar)**

Run: `export PATH=$PATH:/usr/local/go/bin && go test ./monitor -run 'TestWriteTarget|TestRunHook' -v`
Expected: PASS nos quatro testes.

- [ ] **Step 5: Commit**

```bash
git add monitor/trigger.go monitor/trigger_test.go
git commit -m "feat(monitor): write target.json and run configurable hook"
```

---

### Task 6: scanner — orquestrar uma passada de detecção

**Files:**
- Create: `monitor/scanner.go`
- Test: `monitor/scanner_test.go`

**Interfaces:**
- Consumes: `Puzzle` (T1), `ChainSource`/`Status`/`Tx`/`TxInput` (T2), `extractPubkey` (T3), `State`/`loadState` (T4), `Target`/`writeTarget`/`runHook`/`nowRFC3339` (T5).
- Produces:
  - `type Scanner struct { Puzzles []Puzzle; Source ChainSource; State *State; OutputDir string; HookCmd string }`
  - `func (sc *Scanner) scanOnce()`

- [ ] **Step 1: Escrever o teste que falha**

Create `monitor/scanner_test.go`:

```go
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
```

- [ ] **Step 2: Rodar o teste e confirmar que falha**

Run: `export PATH=$PATH:/usr/local/go/bin && go test ./monitor -run TestScanOnce`
Expected: FAIL na compilação (`undefined: Scanner`).

- [ ] **Step 3: Implementar**

Create `monitor/scanner.go`:

```go
package main

import "log"

// Scanner runs detection passes over the puzzle set against a ChainSource.
type Scanner struct {
	Puzzles   []Puzzle
	Source    ChainSource
	State     *State
	OutputDir string
	HookCmd   string
}

// scanOnce runs one detection pass: for each not-yet-fired puzzle, if its address
// has balance > 0 AND has spent (pubkey exposed), extract+validate the pubkey,
// write the target, run the hook, and mark it fired. Per-puzzle errors are logged
// and skipped — the pass never aborts.
func (sc *Scanner) scanOnce() {
	for _, p := range sc.Puzzles {
		if sc.State.Has(p.Num) {
			continue
		}
		st, err := sc.Source.AddressStatus(p.Address)
		if err != nil {
			log.Printf("puzzle %d (%s): address status error: %v", p.Num, p.Address, err)
			continue
		}
		if st.BalanceSat <= 0 || !st.HasSpent {
			continue // not a Class-1 target
		}
		tx, err := sc.Source.SpendingTx(p.Address)
		if err != nil {
			log.Printf("puzzle %d (%s): spending tx error: %v", p.Num, p.Address, err)
			continue
		}
		pubkey, err := extractPubkey(tx, p.Address, p.Hash160)
		if err != nil {
			log.Printf("puzzle %d (%s): pubkey extraction failed: %v", p.Num, p.Address, err)
			continue
		}
		t := Target{
			Puzzle:     p.Num,
			Address:    p.Address,
			Pubkey:     pubkey,
			BalanceSat: st.BalanceSat,
			SourceTxid: tx.Txid,
			DetectedAt: nowRFC3339(),
		}
		t.Range.Min = p.Min
		t.Range.Max = p.Max
		path, err := writeTarget(sc.OutputDir, t)
		if err != nil {
			log.Printf("puzzle %d: write target failed: %v", p.Num, err)
			continue
		}
		log.Printf("TARGET puzzle %d: pubkey exposed, balance %d sat -> %s", p.Num, st.BalanceSat, path)
		if err := runHook(sc.HookCmd, path); err != nil {
			log.Printf("puzzle %d: hook failed: %v", p.Num, err)
		}
		if err := sc.State.Mark(p.Num); err != nil {
			log.Printf("puzzle %d: state mark failed: %v", p.Num, err)
		}
	}
}
```

- [ ] **Step 4: Rodar os testes (devem passar)**

Run: `export PATH=$PATH:/usr/local/go/bin && go test ./monitor -run TestScanOnce -v`
Expected: PASS em `TestScanOnceClass1` e `TestScanOnceSurvivesSourceError`.

- [ ] **Step 5: Commit**

```bash
git add monitor/scanner.go monitor/scanner_test.go
git commit -m "feat(monitor): scanner detection pass with dedup and resilience"
```

---

### Task 7: main — wiring, config e loop

**Files:**
- Create: `monitor/main.go`

**Interfaces:**
- Consumes: `loadPuzzles` (T1), `NewMempoolSpaceSource` (T2), `loadState` (T4), `Scanner`/`scanOnce` (T6).

- [ ] **Step 1: Implementar**

Create `monitor/main.go`:

```go
package main

import (
	"flag"
	"log"
	"time"
)

func main() {
	hash160Path := flag.String("hash160s", "data/hash160s.json", "path to hash160s.json")
	rangesPath := flag.String("ranges", "data/ranges.json", "path to ranges.json")
	apiBase := flag.String("api", "https://mempool.space/api", "mempool.space API base URL")
	hookCmd := flag.String("hook", "", "command run on detection ('{target}' placeholder, else target path appended)")
	outputDir := flag.String("out", "targets", "directory for target_<puzzle>.json files")
	statePath := flag.String("state", "monitor_state.json", "path to persisted fired-state file")
	interval := flag.Duration("interval", 10*time.Minute, "scan interval")
	flag.Parse()

	puzzles, err := loadPuzzles(*hash160Path, *rangesPath)
	if err != nil {
		log.Fatalf("load puzzles: %v", err)
	}
	state, err := loadState(*statePath)
	if err != nil {
		log.Fatalf("load state: %v", err)
	}
	sc := &Scanner{
		Puzzles:   puzzles,
		Source:    NewMempoolSpaceSource(*apiBase),
		State:     state,
		OutputDir: *outputDir,
		HookCmd:   *hookCmd,
	}
	log.Printf("monitor: %d puzzles, scanning every %s via %s", len(puzzles), *interval, *apiBase)
	sc.scanOnce() // immediate scan at startup
	ticker := time.NewTicker(*interval)
	defer ticker.Stop()
	for range ticker.C {
		sc.scanOnce()
	}
}
```

- [ ] **Step 2: Build (deve compilar sem cgo)**

Run: `export PATH=$PATH:/usr/local/go/bin && go build ./monitor`
Expected: compila sem erro, sem exigir `CGO_ENABLED`/nvcc.

- [ ] **Step 3: Rodar a suíte inteira do monitor**

Run: `export PATH=$PATH:/usr/local/go/bin && go test ./monitor -v`
Expected: todos os testes das Tasks 1-6 PASS.

- [ ] **Step 4: Smoke manual contra a API real (a partir da raiz do projeto)**

Run:
```bash
export PATH=$PATH:/usr/local/go/bin
go build -o monitor_bin ./monitor
timeout 90 ./monitor_bin -interval 1h -hook '' -out /tmp/mon_targets || true
```
Expected: imprime `monitor: 161 puzzles, scanning every 1h0m0s via https://mempool.space/api`, faz um scan (a maioria dos puzzles baixos tem saldo 0 → ignorados; os abertos sem gasto → ignorados). Quaisquer alvos Classe 1 detectados aparecem como linhas `TARGET puzzle N ...` e geram `/tmp/mon_targets/target_N.json`. Erros de API são logados sem derrubar o processo. (É esperado terminar pelo `timeout`; o daemon roda indefinidamente.) Remova `monitor_bin` depois (`rm monitor_bin`); ele não deve ser commitado.

- [ ] **Step 5: Commit**

```bash
git add monitor/main.go
git commit -m "feat(monitor): wiring, config flags, and scan loop"
```

---

## Self-Review

**Spec coverage:**
- "scan periódico via API pública (mempool.space)" → Task 2 (`MempoolSpaceSource`) + Task 7 (loop/interval). ✓
- "detecção de alvos Classe 1 (saldo>0 E gastou)" → Task 6 (`scanOnce`). ✓
- "extração e validação da pubkey" → Task 3 (`extractPubkey`, valida hash160). ✓
- "gravação do target_<puzzle>.json (contrato)" → Task 5 (`writeTarget`, `Target`). ✓
- "disparo de comando-hook configurável ({target}/append)" → Task 5 (`runHook`). ✓
- "estado persistido p/ não re-disparar" → Task 4 (`State`) + Task 6 (dedup). ✓
- "Go puro, sem cgo, em monitor/" → todas as tasks (`package main` em `monitor/`, build `go build ./monitor`). ✓
- "derivar endereço P2PKH" → Task 1. ✓
- "resiliência: erro por endereço não derruba; backoff transitório" → Task 6 (log+skip, teste `TestScanOnceSurvivesSourceError`) + Task 2 (`getJSON` retry/backoff, teste `TestMempoolSourceRetriesTransient`). ✓
- "fora de escopo: WebSocket, Classe 2, nó próprio, solver" → não implementados; `ChainSource` deixa o seam. ✓

**Placeholder scan:** sem TBD/TODO; todo passo de código tem o código completo. ✓

**Type consistency:** `Puzzle`{Num,Hash160,Address,Min,Max} (T1) usado em T6. `ChainSource`/`Status`{BalanceSat,HasSpent}/`Tx`{Txid,Inputs}/`TxInput`{PrevoutAddress,ScriptSigASM} (T2) usados em T3/T6 e nos mocks. `extractPubkey(Tx,string,[]byte)(string,error)` (T3) chamado em T6. `State`/`loadState`/`Has`/`Mark` (T4) em T6/T7. `Target` + `writeTarget(string,Target)(string,error)` + `runHook(string,string)error` + `nowRFC3339()` (T5) em T6. `Scanner`{Puzzles,Source,State,OutputDir,HookCmd}/`scanOnce()` (T6) em T7. Constantes de teste `pk1`/`pk1Hash160` definidas em `pubkey_test.go` (T3) e reusadas em `scanner_test.go` (T6) — mesmo pacote de teste. ✓
