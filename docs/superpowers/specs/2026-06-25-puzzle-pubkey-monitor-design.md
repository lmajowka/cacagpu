# Monitor de pubkey exposta dos Bitcoin Puzzles (Sub-projeto A)

**Data:** 2026-06-25
**Status:** Aprovado para implementação

## Contexto

Os Bitcoin Puzzles abertos têm ranges grandes demais para força bruta (puzzle 71 ≈
2^70 chaves; ~122 mil anos numa GPU). O único atalho real é **Pollard kangaroo**,
que resolve em ~2^(N/2) — mas exige a **chave pública** do alvo, não só o `hash160`.

Uma pubkey P2PKH só fica exposta quando o endereço é **gasto** (a tx de gasto
revela a pubkey no scriptSig). Como um gasto P2PKH consome o UTXO inteiro, no
instante em que a pubkey de um endereço nunca-gasto aparece, o saldo já está
saindo na mesma transação — quase sempre porque **quem já resolveu** está varrendo
o prêmio. Logo, correr atrás de gasto em mempool é, na maioria dos casos, perseguir
um concorrente que já tem a chave.

Quem expõe a pubkey **sem** levar o dinheiro é basicamente o **criador do puzzle**
(reveals deliberados — foi assim que puzzles altos viraram alvo de kangaroo),
re-financiamentos de endereços já gastos, ou erro. Esses são os alvos atacáveis.

## Objetivo

Detectar puzzles **abertos** (saldo > 0) cuja **pubkey já está exposta** (≥1 gasto
no histórico) e ainda têm prêmio vivo — a "Classe 1", pato sentado para o kangaroo.
Ao detectar, gravar um artefato de alvo `(pubkey, range, …)` e disparar um comando
configurável (o futuro solver kangaroo, Sub-projeto B). Re-escanear periodicamente
para pegar reveals/re-financiamentos novos.

Este é o Sub-projeto A da iniciativa "monitor + kangaroo". O Sub-projeto B (solver)
tem seu próprio ciclo e consome o artefato de alvo definido aqui.

## Escopo

**Dentro:** scan periódico dos endereços de puzzle via API pública (mempool.space),
detecção de alvos Classe 1, extração e validação da pubkey, gravação do
`target_<puzzle>.json`, disparo de um comando-hook configurável, estado persistido
para não re-disparar.

**Fora (YAGNI, evolução futura atrás da mesma interface `ChainSource`):**
- Watch de mempool por WebSocket (corrida em tempo real).
- "Classe 2" dinâmica (disparo ao ver gasto que ainda deixa saldo).
- Nó Bitcoin próprio (bitcoind RPC).
- O solver kangaroo em si (Sub-projeto B).

**Restrição de build:** o monitor é **Go puro, sem cgo/CUDA** — deve compilar e
testar sem o toolchain NVIDIA. Logo vive em seu **próprio pacote/binário**
(`monitor/`, `package main`), separado do `package main` raiz que tem o cgo da GPU.
Build: `go build ./monitor`; testes: `go test ./monitor` (sem `CGO_ENABLED`/nvcc).

## Definição do alvo (Classe 1)

Para cada índice de puzzle `i` (1-based), com `hash160[i]` e `range[i]`:
- Deriva o endereço **P2PKH mainnet** (version byte 0x00, base58check) a partir do
  `hash160`.
- Consulta o status do endereço. É **alvo** sse e somente se:
  - **saldo atual > 0** (prêmio vivo; saldo 0 = resolvido/varrido → ignora), **e**
  - **tem ≥1 gasto** no histórico (`spent_txo_count > 0` → pubkey exposta).
- A pubkey é extraída da tx de gasto e **validada**: `hash160(pubkey)` deve bater
  com `hash160[i]`; se não bater, é erro (loga, não dispara).

Endereços sem gasto (pubkey oculta) e endereços com saldo 0 **não** são alvos na
v1. (No futuro a Classe 2 poderá disparar em gastos que deixem saldo residual.)

## Arquitetura

Componentes isolados, cada um com responsabilidade única e interface testável.

### `puzzleset`
Carrega `data/hash160s.json` + `data/ranges.json` (mesmos arquivos do finder,
caminhos relativos ao cwd), alinha por índice e deriva o endereço P2PKH de cada
hash160 (via `btcutil`). Expõe a lista de `(puzzle#, hash160, address, range)`.

### `ChainSource` (interface)
Abstrai a fonte da blockchain. Métodos mínimos:
- `AddressStatus(addr string) (Status, error)` — `Status{BalanceSat int64, HasSpent bool, SpendingTxids []string}`.
- `Tx(txid string) (Tx, error)` — inputs da tx (scriptSig/witness) para extração da pubkey.

> **Nota (as-built):** a interface final expõe `AddressStatus(addr)` + `SpendingTx(addr)` — a busca da tx de gasto foi consolidada num único call a `/address/{addr}/txs`, dispensando `SpendingTxids`/`Tx(txid)`.

Implementação default: **`MempoolSpaceSource`** sobre a REST de mempool.space
(`GET /api/address/{addr}` → `chain_stats`/`mempool_stats`; `GET /api/tx/{txid}`).
A interface permite mock nos testes e, no futuro, um backend de nó próprio.

### `pubkeyExtractor`
Dado um `Tx` de gasto e o `hash160` esperado, encontra o input que gasta o endereço
e extrai a pubkey do scriptSig P2PKH (`<sig> <pubkey>`, comprimida 33B ou não
comprimida 65B). Valida `hash160(pubkey) == esperado`. Retorna a pubkey em hex.

### `scanner` (loop)
A cada `ScanInterval`, percorre os endereços do `puzzleset`, chama `ChainSource`,
aplica a regra de Classe 1, e para cada **novo** alvo (não presente no estado
persistido) chama o `trigger`. Marca o alvo como disparado no estado. No startup
faz um scan imediato (Classe 1 já existente).

### `trigger`
Para um alvo detectado:
1. Grava `<OutputDir>/target_<puzzle>.json` =
   `{ "puzzle": N, "address": "...", "pubkey": "<hex>", "range": {"min":"0x..","max":"0x.."}, "balance_sat": 12345, "source_txid": "...", "detected_at": "RFC3339" }`.
2. Executa o **comando-hook** configurável passando o caminho do `target.json`:
   se a string do comando contém o placeholder `{target}`, ele é substituído pelo
   caminho; caso contrário, o caminho é **anexado como último argumento**. Ex.:
   `./kangaroo --target {target}` ou `./kangaroo`. Falha do hook (exit ≠ 0) é
   logada, não derruba o daemon.
3. Loga o evento.

### `state`
Conjunto persistido (arquivo JSON) de puzzles já disparados, para sobreviver a
restart e não re-disparar/re-executar o hook. Carregado no startup, salvo a cada
novo disparo.

### Config
Arquivo/flags/env: `ScanInterval` (default ex. 10min), `APIBaseURL`
(default `https://mempool.space/api`), `HookCommand` (opcional; se vazio, só grava
target + loga), `OutputDir`, `StatePath`.

## Fluxo de dados

```
startup → carrega puzzleset + state
  ↓
loop a cada ScanInterval:
  para cada endereço:
    ChainSource.AddressStatus → {balance, hasSpent}
    se balance>0 E hasSpent E puzzle não-disparado:
       ChainSource.Tx(spendingTxid) → pubkeyExtractor → valida hash160
       trigger: grava target.json → executa hook → loga → marca no state
```

## Tratamento de erros

- API fora/timeout/HTTP 429 (rate limit): **retry com backoff exponencial**; após
  esgotar, loga e segue para o próximo endereço — **nunca derruba o daemon**.
- Pubkey que não valida contra o `hash160`: loga erro, **não** dispara (evita alvo
  corrompido).
- Hook falha (exit ≠ 0): loga, mantém o alvo marcado como disparado (não re-executa
  em loop); operador decide re-rodar manualmente.
- Estado corrompido/ausente: começa vazio (re-escaneia tudo; idempotente).

## Testes

Tudo com `ChainSource` **mockado** (sem rede):
- nunca gastou (hasSpent=false, balance>0) → **não** dispara.
- gastou e saldo 0 → **não** dispara.
- gastou e saldo > 0 (Classe 1) → **dispara**: target.json correto + hook chamado.
- re-financiado (gastou + saldo novo) → dispara.
- pubkey extraída não bate no hash160 → erro, **não** dispara.
- dedup: alvo já no state → **não** re-dispara.
- backoff: source devolve erro transitório depois sucesso → recupera sem cair.

Mais: teste de `puzzleset` (derivação P2PKH de um hash160 conhecido → endereço
esperado), teste do `pubkeyExtractor` (scriptSig real → pubkey correta), e um teste
de integração **opcional/pulável** (`-tags integration` ou skip por env) contra a
API real de mempool.space.

## Arquivos (previstos; detalhados no plano)

- `monitor/main.go` — wiring, config, loop.
- `monitor/puzzleset.go` (+ `_test.go`)
- `monitor/chainsource.go` — interface + `MempoolSpaceSource` (+ mock no teste)
- `monitor/pubkey.go` (+ `_test.go`)
- `monitor/scanner.go` (+ `_test.go`)
- `monitor/trigger.go` (+ `_test.go`)
- `monitor/state.go`

## Riscos

- **Rate limit da API pública:** mitigado por intervalo de scan em minutos (não
  segundos) + backoff; ~90 endereços por scan é trivial.
- **Formato de scriptSig variável:** P2PKH dos puzzles é o caso simples
  `<sig> <pubkey>`; a validação `hash160(pubkey)==alvo` é a rede de segurança contra
  parse errado.
- **Dependência de terceiro (mempool.space):** isolada atrás de `ChainSource`;
  trocar por nó próprio depois não toca scanner/trigger.
